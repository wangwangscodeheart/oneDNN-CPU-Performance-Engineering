#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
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
    double max_ms;
};

exec_stats_t time_exec_iters(const primitive &prim, stream &strm,
        std::unordered_map<int, memory> &args, int iters, bool warmup) {
    if (warmup) {
        prim.execute(strm, args);
        strm.wait();
    }
    double best = 1e30, total = 0.0, worst = 0.0;
    for (int i = 0; i < iters; ++i) {
        const auto t0 = clk::now();
        prim.execute(strm, args);
        strm.wait();
        const double dt = ms_since(t0);
        best = std::min(best, dt);
        worst = std::max(worst, dt);
        total += dt;
    }
    return {best, total / iters, worst};
}

double time_one(const primitive &prim, stream &strm,
        std::unordered_map<int, memory> &args) {
    const auto t0 = clk::now();
    prim.execute(strm, args);
    strm.wait();
    return ms_since(t0);
}

struct matmul_case_t {
    engine &eng;
    stream &strm;
    int64_t M, K, N;
    memory::desc a_md, b_md, c_md;
    memory a_mem, b_mem, c_mem;
    matmul::primitive_desc pd;
    matmul prim;
    std::unordered_map<int, memory> args;

    matmul_case_t(engine &e, stream &s, int64_t M_, int64_t K_, int64_t N_)
        : eng(e)
        , strm(s)
        , M(M_)
        , K(K_)
        , N(N_)
        , a_md({M_, K_}, memory::data_type::f32, memory::format_tag::ab)
        , b_md({K_, N_}, memory::data_type::f32, memory::format_tag::ab)
        , c_md({M_, N_}, memory::data_type::f32, memory::format_tag::ab)
        , a_mem(a_md, eng)
        , b_mem(b_md, eng)
        , c_mem(c_md, eng)
        , pd(eng, a_md, b_md, c_md)
        , prim(pd) {
        fill_f32(a_mem, 1.0f);
        fill_f32(b_mem, 0.01f);
        fill_f32(c_mem, 0.0f);
        args[DNNL_ARG_SRC] = a_mem;
        args[DNNL_ARG_WEIGHTS] = b_mem;
        args[DNNL_ARG_DST] = c_mem;
    }
};

int run_lifecycle(engine &eng, stream &strm, int64_t M, int64_t K, int64_t N,
        int iters) {
    const int saved_cap = get_primitive_cache_capacity();
    // Initialize runtime with a tiny unrelated primitive first so cold timing
    // is not polluted by first-use library/OpenMP initialization.
    {
        matmul_case_t tiny(eng, strm, 2, 2, 2);
        time_one(tiny.prim, strm, tiny.args);
    }
    const memory::desc a_md({M, K}, memory::data_type::f32, memory::format_tag::ab);
    const memory::desc b_md({K, N}, memory::data_type::f32, memory::format_tag::ab);
    const memory::desc c_md({M, N}, memory::data_type::f32, memory::format_tag::ab);

    // Cold: primitive cache disabled.
    set_primitive_cache_capacity(0);
    double pd_cold_ms = 0.0, prim_cold_ms = 0.0;
    {
        const auto t0 = clk::now();
        matmul::primitive_desc pd(eng, a_md, b_md, c_md);
        pd_cold_ms = ms_since(t0);
        const auto t1 = clk::now();
        matmul prim(pd);
        prim_cold_ms = ms_since(t1);
    }
    // Re-create cold and actually execute first time.
    set_primitive_cache_capacity(0);
    double cold_create_ms = 0.0, first_exec_ms = 0.0, warmup_exec_ms = 0.0;
    exec_stats_t steady {0, 0, 0};
    {
        const auto t0 = clk::now();
        matmul::primitive_desc pd(eng, a_md, b_md, c_md);
        matmul prim(pd);
        cold_create_ms = ms_since(t0);

        memory a_mem(a_md, eng), b_mem(b_md, eng), c_mem(c_md, eng);
        fill_f32(a_mem, 1.0f);
        fill_f32(b_mem, 0.01f);
        fill_f32(c_mem, 0.0f);
        std::unordered_map<int, memory> args;
        args[DNNL_ARG_SRC] = a_mem;
        args[DNNL_ARG_WEIGHTS] = b_mem;
        args[DNNL_ARG_DST] = c_mem;
        first_exec_ms = time_one(prim, strm, args);
        warmup_exec_ms = time_one(prim, strm, args);
        steady = time_exec_iters(prim, strm, args, iters, false);
    }

    // Cached creation (default capacity restored). Create twice first so the
    // primitive cache is populated, then time the cache-hit creation.
    set_primitive_cache_capacity(saved_cap > 0 ? saved_cap : 1024);
    for (int w = 0; w < 2; ++w) {
        matmul::primitive_desc pdw(eng, a_md, b_md, c_md);
        matmul primw(pdw);
    }
    double pd_cached_ms = 0.0, prim_cached_ms = 0.0;
    {
        const auto t0 = clk::now();
        matmul::primitive_desc pd(eng, a_md, b_md, c_md);
        pd_cached_ms = ms_since(t0);
        const auto t1 = clk::now();
        matmul prim(pd);
        prim_cached_ms = ms_since(t1);
    }
    const int cache_cap_now = get_primitive_cache_capacity();
    std::printf(
            "M4LIFE shape=%lldx%lld:%lldx%lld iters=%d "
            "pd_cold_ms=%.6f prim_cold_ms=%.6f cold_create_total_ms=%.6f "
            "pd_cached_ms=%.6f prim_cached_ms=%.6f cached_create_total_ms=%.6f "
            "first_exec_ms=%.6f warmup_exec_ms=%.6f steady_min_ms=%.6f "
            "steady_avg_ms=%.6f steady_max_ms=%.6f cache_cap_saved=%d "
            "cache_cap_after=%d\n",
            (long long)M, (long long)K, (long long)K, (long long)N, iters,
            pd_cold_ms, prim_cold_ms, cold_create_ms, pd_cached_ms,
            prim_cached_ms, pd_cached_ms + prim_cached_ms, first_exec_ms,
            warmup_exec_ms, steady.min_ms, steady.avg_ms, steady.max_ms,
            saved_cap, cache_cap_now);
    return 0;
}

int run_coldwarm(engine &eng, stream &strm, int64_t M, int64_t K, int64_t N,
        int iters) {
    matmul_case_t c(eng, strm, M, K, N);
    const exec_stats_t warm = time_exec_iters(c.prim, c.strm, c.args, iters, true);

    // F1(a): flush-based cold. 64 MiB write pass over a zeroed buffer before
    // each timed execution. Approximate eviction only; not a proof of clean
    // caches.
    std::vector<char> flush(64u * 1024u * 1024u, 0);
    double cold_best = 1e30, cold_total = 0.0;
    for (int i = 0; i < iters; ++i) {
        for (size_t p = 0; p < flush.size(); p += 64)
            flush[p] = static_cast<char>(p + i);
        const double dt = time_one(c.prim, c.strm, c.args);
        cold_best = std::min(cold_best, dt);
        cold_total += dt;
    }

    // F1(b): streaming/rotation over multiple distinct weight buffers. The
    // aggregate weight footprint exceeds L3 for small-W shapes and is >2x W
    // for large-W shapes.
    const size_t w_bytes = static_cast<size_t>(K) * N * sizeof(float);
    int nbufs = static_cast<int>((96u * 1024u * 1024u) / std::max<size_t>(w_bytes, 1));
    nbufs = std::max(2, std::min(4, nbufs));
    std::vector<memory> bbufs;
    std::vector<std::unordered_map<int, memory>> rargs;
    for (int b = 0; b < nbufs; ++b) {
        bbufs.emplace_back(c.b_md, eng);
        fill_f32(bbufs.back(), 0.01f * static_cast<float>(b + 1));
        std::unordered_map<int, memory> a;
        a[DNNL_ARG_SRC] = c.a_mem;
        a[DNNL_ARG_WEIGHTS] = bbufs.back();
        a[DNNL_ARG_DST] = c.c_mem;
        rargs.push_back(a);
    }
    // warm-up all buffer addresses once
    for (int b = 0; b < nbufs; ++b)
        time_one(c.prim, c.strm, rargs[b]);
    double rot_best = 1e30, rot_total = 0.0;
    for (int i = 0; i < iters; ++i) {
        const double dt = time_one(c.prim, c.strm, rargs[i % nbufs]);
        rot_best = std::min(rot_best, dt);
        rot_total += dt;
    }

    // F3: weight content change in the same buffer (refill untimed, execute
    // timed). Values change every iteration while addresses stay fixed.
    std::vector<float> src(static_cast<size_t>(K) * N);
    for (size_t i = 0; i < src.size(); ++i)
        src[i] = 0.01f * static_cast<float>(1 + (i % 7));
    float *bp = static_cast<float *>(c.b_mem.get_data_handle());
    double chg_best = 1e30, chg_total = 0.0;
    for (int i = 0; i < iters; ++i) {
        // untimed content change: modify first element per 64-element block
        for (size_t p = 0; p < src.size(); p += 64)
            bp[p] = src[(p + i) % src.size()] * static_cast<float>(i + 1);
        const double dt = time_one(c.prim, c.strm, c.args);
        chg_best = std::min(chg_best, dt);
        chg_total += dt;
    }

    std::printf(
            "M4CW shape=%lldx%lld:%lldx%lld iters=%d weight_bytes=%zu "
            "nbufs=%d warm_min_ms=%.6f warm_avg_ms=%.6f cold_min_ms=%.6f "
            "cold_avg_ms=%.6f rotate_min_ms=%.6f rotate_avg_ms=%.6f "
            "weightchange_min_ms=%.6f weightchange_avg_ms=%.6f "
            "cold_over_warm=%.3f rotate_over_warm=%.3f chg_over_warm=%.3f\n",
            (long long)M, (long long)K, (long long)K, (long long)N, iters,
            w_bytes, nbufs, warm.min_ms, warm.avg_ms, cold_best,
            cold_total / iters, rot_best, rot_total / iters, chg_best,
            chg_total / iters, cold_best / warm.min_ms,
            rot_best / warm.min_ms, chg_best / warm.min_ms);
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 5) {
        std::fprintf(stderr,
                "usage:\n"
                "  m4_probe lifecycle M K N [iters]\n"
                "  m4_probe coldwarm M K N [iters]\n");
        return 2;
    }
    engine eng(engine::kind::cpu, 0);
    stream strm(eng);
    const std::string mode = argv[1];
    const int64_t M = std::strtoll(argv[2], nullptr, 10);
    const int64_t K = std::strtoll(argv[3], nullptr, 10);
    const int64_t N = std::strtoll(argv[4], nullptr, 10);
    const int iters = argc >= 6 ? std::atoi(argv[5]) : 10;
    if (M <= 0 || K <= 0 || N <= 0 || iters <= 0) return 2;
    if (mode == "lifecycle") return run_lifecycle(eng, strm, M, K, N, iters);
    if (mode == "coldwarm") return run_coldwarm(eng, strm, M, K, N, iters);
    std::fprintf(stderr, "invalid mode\n");
    return 2;
}
