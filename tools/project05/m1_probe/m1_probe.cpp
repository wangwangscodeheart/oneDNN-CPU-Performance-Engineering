#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "oneapi/dnnl/dnnl.hpp"

using namespace dnnl;

namespace {

using clk = std::chrono::steady_clock;

double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

void fill_f32(memory &m, float value) {
    float *p = static_cast<float *>(m.get_data_handle());
    const size_t n = m.get_desc().get_size() / sizeof(float);
    for (size_t i = 0; i < n; ++i)
        p[i] = value;
}

struct exec_stats_t {
    double min_ms;
    double avg_ms;
};

exec_stats_t time_exec(const primitive &prim, stream &strm,
        std::unordered_map<int, memory> &args, int iters) {
    prim.execute(strm, args);
    strm.wait();
    double best = 1e30;
    double total = 0.0;
    for (int i = 0; i < iters; ++i) {
        const auto t0 = clk::now();
        prim.execute(strm, args);
        strm.wait();
        const double dt = ms_since(t0);
        best = std::min(best, dt);
        total += dt;
    }
    return {best, total / iters};
}

struct lifecycle_t {
    double plain_create_cold_ms = 0.0;
    double plain_create_cached_ms = 0.0;
    double plain_exec_min_ms = 0.0;
    double plain_exec_avg_ms = 0.0;
    double prepack_create_cold_ms = 0.0;
    double prepack_create_cached_ms = 0.0;
    double reorder_create_cold_ms = 0.0;
    double reorder_exec_ms = 0.0;
    double prepacked_exec_min_ms = 0.0;
    double prepacked_exec_avg_ms = 0.0;
};

lifecycle_t run_lifecycle(engine &eng, stream &strm, int64_t M, int64_t K,
        int64_t N, int iters) {
    lifecycle_t r;
    const memory::desc a_md({M, K}, memory::data_type::f32, memory::format_tag::ab);
    const memory::desc b_plain_md(
            {K, N}, memory::data_type::f32, memory::format_tag::ab);
    const memory::desc b_any_md(
            {K, N}, memory::data_type::f32, memory::format_tag::any);
    const memory::desc c_md({M, N}, memory::data_type::f32, memory::format_tag::ab);

    memory a_mem(a_md, eng);
    memory b_plain_mem(b_plain_md, eng);
    memory c_mem(c_md, eng);
    fill_f32(a_mem, 1.0f);
    fill_f32(b_plain_mem, 0.01f);
    fill_f32(c_mem, 0.0f);

    // Plain path: cold primitive creation (includes JIT), then cached creation.
    matmul::primitive_desc plain_pd;
    primitive plain_prim;
    {
        const auto t0 = clk::now();
        plain_pd = matmul::primitive_desc(eng, a_md, b_plain_md, c_md);
        plain_prim = matmul::primitive(plain_pd);
        r.plain_create_cold_ms = ms_since(t0);
    }
    {
        const auto t0 = clk::now();
        matmul::primitive_desc pd2(eng, a_md, b_plain_md, c_md);
        primitive prim2(pd2);
        r.plain_create_cached_ms = ms_since(t0);
    }
    {
        std::unordered_map<int, memory> args;
        args[DNNL_ARG_SRC] = a_mem;
        args[DNNL_ARG_WEIGHTS] = b_plain_mem;
        args[DNNL_ARG_DST] = c_mem;
        const auto s = time_exec(plain_prim, strm, args, iters);
        r.plain_exec_min_ms = s.min_ms;
        r.plain_exec_avg_ms = s.avg_ms;
    }

    // Prepacked path: create pd resolving any B layout, reorder weights once.
    memory b_blocked_mem;
    {
        const auto t0 = clk::now();
        matmul::primitive_desc blocked_pd
                = matmul::primitive_desc(eng, a_md, b_any_md, c_md);
        matmul blocked_prim(blocked_pd);
        r.prepack_create_cold_ms = ms_since(t0);

        const auto t1 = clk::now();
        const memory::desc b_blocked_md = blocked_pd.weights_desc();
        reorder::primitive_desc reorder_pd
                = reorder::primitive_desc(eng, b_plain_md, eng, b_blocked_md);
        reorder reorder_prim(reorder_pd);
        r.reorder_create_cold_ms = ms_since(t1);

        b_blocked_mem = memory(b_blocked_md, eng);
        {
            std::unordered_map<int, memory> rargs;
            rargs[DNNL_ARG_SRC] = b_plain_mem;
            rargs[DNNL_ARG_DST] = b_blocked_mem;
            const auto t2 = clk::now();
            reorder_prim.execute(strm, rargs);
            strm.wait();
            r.reorder_exec_ms = ms_since(t2);
        }

        const auto t3 = clk::now();
        matmul::primitive_desc pd2(eng, a_md, b_any_md, c_md);
        matmul prim2(pd2);
        r.prepack_create_cached_ms = ms_since(t3);

        std::unordered_map<int, memory> args;
        args[DNNL_ARG_SRC] = a_mem;
        args[DNNL_ARG_WEIGHTS] = b_blocked_mem;
        args[DNNL_ARG_DST] = c_mem;
        const auto s = time_exec(blocked_prim, strm, args, iters);
        r.prepacked_exec_min_ms = s.min_ms;
        r.prepacked_exec_avg_ms = s.avg_ms;
    }
    return r;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                "usage:\n"
                "  m1_probe lifecycle M K N [iters] [reuse_csv]\n"
                "  m1_probe single M K N [wtag:ab|any]\n");
        return 2;
    }
    engine eng(engine::kind::cpu, 0);
    stream strm(eng);
    const std::string mode = argv[1];
    if (mode == "lifecycle" && argc >= 5) {
        const int64_t M = std::strtoll(argv[2], nullptr, 10);
        const int64_t K = std::strtoll(argv[3], nullptr, 10);
        const int64_t N = std::strtoll(argv[4], nullptr, 10);
        const int iters = argc >= 6 ? std::atoi(argv[5]) : 20;
        const std::string reuse_csv = argc >= 7 ? argv[6] : "1,10,100";
        const auto r = run_lifecycle(eng, strm, M, K, N, iters);
        std::printf(
                "M1LIFE shape=%lldx%lld:%lldx%lld iters=%d "
                "plain_create_cold_ms=%.6f plain_create_cached_ms=%.6f "
                "plain_exec_min_ms=%.6f plain_exec_avg_ms=%.6f "
                "prepack_create_cold_ms=%.6f prepack_create_cached_ms=%.6f "
                "reorder_create_cold_ms=%.6f reorder_exec_ms=%.6f "
                "prepacked_exec_min_ms=%.6f prepacked_exec_avg_ms=%.6f\n",
                (long long)M, (long long)K, (long long)K, (long long)N, iters,
                r.plain_create_cold_ms, r.plain_create_cached_ms,
                r.plain_exec_min_ms, r.plain_exec_avg_ms,
                r.prepack_create_cold_ms, r.prepack_create_cached_ms,
                r.reorder_create_cold_ms, r.reorder_exec_ms,
                r.prepacked_exec_min_ms, r.prepacked_exec_avg_ms);
        size_t pos = 0;
        while (pos < reuse_csv.size()) {
            size_t comma = reuse_csv.find(',', pos);
            if (comma == std::string::npos) comma = reuse_csv.size();
            const int R = std::atoi(reuse_csv.substr(pos, comma - pos).c_str());
            if (R > 0) {
                const double plain_total = r.plain_create_cold_ms
                        + R * r.plain_exec_min_ms;
                const double prepack_total_keep = r.prepack_create_cold_ms
                        + r.reorder_create_cold_ms + r.reorder_exec_ms
                        + R * r.prepacked_exec_min_ms;
                const double prepack_total_changing = r.prepack_create_cold_ms
                        + r.reorder_create_cold_ms
                        + R * (r.reorder_exec_ms + r.prepacked_exec_min_ms);
                std::printf(
                        "M1REUSE shape=%lldx%lld:%lldx%lld reuse=%d "
                        "plain_total_ms=%.6f prepack_reused_total_ms=%.6f "
                        "prepack_reorder_each_total_ms=%.6f "
                        "speedup_plain_over_prepack=%.4f\n",
                        (long long)M, (long long)K, (long long)K, (long long)N,
                        R, plain_total, prepack_total_keep,
                        prepack_total_changing,
                        plain_total / prepack_total_keep);
            }
            pos = comma + 1;
        }
        return 0;
    }
    if (mode == "cache" && argc >= 5) {
        const int64_t M = std::strtoll(argv[2], nullptr, 10);
        const int64_t K = std::strtoll(argv[3], nullptr, 10);
        const int64_t N = std::strtoll(argv[4], nullptr, 10);
        const int iters = argc >= 6 ? std::atoi(argv[5]) : 5;
        const memory::desc a_md(
                {M, K}, memory::data_type::f32, memory::format_tag::ab);
        const memory::desc b_md(
                {K, N}, memory::data_type::f32, memory::format_tag::ab);
        const memory::desc c_md(
                {M, N}, memory::data_type::f32, memory::format_tag::ab);
        matmul::primitive_desc pd(eng, a_md, b_md, c_md);
        memory a_mem(a_md, eng);
        memory b_mem(b_md, eng);
        memory c_mem(c_md, eng);
        fill_f32(a_mem, 1.0f);
        fill_f32(b_mem, 0.01f);
        fill_f32(c_mem, 0.0f);
        matmul prim(pd);
        std::unordered_map<int, memory> args;
        args[DNNL_ARG_SRC] = a_mem;
        args[DNNL_ARG_WEIGHTS] = b_mem;
        args[DNNL_ARG_DST] = c_mem;
        prim.execute(strm, args);
        strm.wait();
        const double warm = time_exec(prim, strm, args, iters).min_ms;
        std::vector<char> flush(64u * 1024u * 1024u, 0);
        double cold_best = 1e30, cold_total = 0.0;
        for (int i = 0; i < iters; ++i) {
            for (size_t p = 0; p < flush.size(); p += 64)
                flush[p] = static_cast<char>(p + i);
            const auto t0 = clk::now();
            prim.execute(strm, args);
            strm.wait();
            const double dt = ms_since(t0);
            cold_best = std::min(cold_best, dt);
            cold_total += dt;
        }
        std::printf(
                "M1CACHE shape=%lldx%lld:%lldx%lld iters=%d warm_min_ms=%.6f "
                "cold_min_ms=%.6f cold_avg_ms=%.6f cold_over_warm=%.3f\n",
                (long long)M, (long long)K, (long long)K, (long long)N, iters,
                warm, cold_best, cold_total / iters, cold_best / warm);
        return 0;
    }
    if (mode == "single" && argc >= 5) {
        const int64_t M = std::strtoll(argv[2], nullptr, 10);
        const int64_t K = std::strtoll(argv[3], nullptr, 10);
        const int64_t N = std::strtoll(argv[4], nullptr, 10);
        const std::string wtag = argc >= 6 ? argv[5] : "ab";
        const memory::desc a_md(
                {M, K}, memory::data_type::f32, memory::format_tag::ab);
        const memory::desc b_md({K, N}, memory::data_type::f32,
                wtag == "any" ? memory::format_tag::any
                              : memory::format_tag::ab);
        const memory::desc c_md(
                {M, N}, memory::data_type::f32, memory::format_tag::ab);
        matmul::primitive_desc pd(eng, a_md, b_md, c_md);
        const auto b_actual = pd.weights_desc();
        memory a_mem(a_md, eng);
        memory b_mem(b_actual, eng);
        memory c_mem(c_md, eng);
        fill_f32(a_mem, 1.0f);
        fill_f32(b_mem, 0.01f);
        fill_f32(c_mem, 0.0f);
        matmul prim(pd);
        if (wtag == "any") {
            memory b_plain(memory::desc(
                                   {K, N}, memory::data_type::f32,
                                   memory::format_tag::ab),
                    eng);
            fill_f32(b_plain, 0.01f);
            reorder::primitive_desc rpd(
                    eng, b_plain.get_desc(), eng, b_actual);
            reorder rprim(rpd);
            std::unordered_map<int, memory> rargs;
            rargs[DNNL_ARG_SRC] = b_plain;
            rargs[DNNL_ARG_DST] = b_mem;
            rprim.execute(strm, rargs);
            strm.wait();
        }
        std::unordered_map<int, memory> args;
        args[DNNL_ARG_SRC] = a_mem;
        args[DNNL_ARG_WEIGHTS] = b_mem;
        args[DNNL_ARG_DST] = c_mem;
        prim.execute(strm, args);
        strm.wait();
        std::printf("M1SINGLE shape=%lldx%lld:%lldx%lld wtag=%s done\n",
                (long long)M, (long long)K, (long long)K, (long long)N,
                wtag.c_str());
        return 0;
    }
    std::fprintf(stderr, "invalid arguments\n");
    return 2;
}

