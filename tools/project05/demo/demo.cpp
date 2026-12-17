#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include "cpu/platform.hpp"
#include "oneapi/dnnl/dnnl.hpp"

using namespace dnnl;

namespace {

using clk = std::chrono::steady_clock;

const char *isa_name(dnnl_cpu_isa_t isa) {
    switch (isa) {
        case dnnl_cpu_isa_sse41: return "sse41";
        case dnnl_cpu_isa_avx: return "avx";
        case dnnl_cpu_isa_avx2: return "avx2";
        case dnnl_cpu_isa_avx2_vnni: return "avx2_vnni";
        case dnnl_cpu_isa_avx2_vnni_2: return "avx2_vnni_2";
        case dnnl_cpu_isa_avx512_core: return "avx512_core";
        case dnnl_cpu_isa_avx512_core_vnni: return "avx512_core_vnni";
        case dnnl_cpu_isa_avx512_core_bf16: return "avx512_core_bf16";
        case dnnl_cpu_isa_avx512_core_fp16: return "avx512_core_fp16";
        case dnnl_cpu_isa_avx10_2: return "avx10_2";
        case dnnl_cpu_isa_default: return "default";
        default: return "other";
    }
}

std::string cpu_brand() {
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0x80000000);
    const unsigned max_leaf = static_cast<unsigned>(regs[0]);
    if (max_leaf < 0x80000004u) return "unknown";
    char buf[49] = {0};
    for (unsigned leaf = 0x80000002u; leaf <= 0x80000004u; ++leaf) {
        __cpuid(regs, static_cast<int>(leaf));
        const size_t off = (leaf - 0x80000002u) * 16u;
        std::memcpy(buf + off, regs, 16);
    }
    std::string s(buf);
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
    return s;
#else
    return "unknown";
#endif
}

void print_info() {
    const dnnl_version_t *v = dnnl_version();
    using namespace dnnl::impl::cpu;
    std::printf(
            "DEMO_INFO brand=\"%s\" logical_cpus=%u onednn_version=%d.%d.%d "
            "onednn_commit=%s isa=%s l1_per_core=%u l2_per_core=%u "
            "l3_per_core=%u cores_api=%u cache_line=%d\n",
            cpu_brand().c_str(), std::thread::hardware_concurrency(),
            v ? v->major : 0, v ? v->minor : 0, v ? v->patch : 0,
            (v && v->hash) ? v->hash : "unknown",
            isa_name(dnnl_get_effective_cpu_isa()),
            platform::get_per_core_cache_size(1),
            platform::get_per_core_cache_size(2),
            platform::get_per_core_cache_size(3), platform::get_num_cores(),
            platform::get_cache_line_size());
}

uint64_t checksum_f32(const float *p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char *b = reinterpret_cast<const unsigned char *>(p);
    const size_t bytes = n * sizeof(float);
    for (size_t i = 0; i < bytes; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

void fill_deterministic(float *p, size_t n, uint32_t seed) {
    uint32_t x = seed;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        const float v = static_cast<float>((x >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
        p[i] = v;
    }
}

double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

int run_once(int64_t M, int64_t K, int64_t N, int iters) {
    engine eng(engine::kind::cpu, 0);
    stream strm(eng);
    const memory::desc a_md({M, K}, memory::data_type::f32, memory::format_tag::ab);
    const memory::desc b_md({K, N}, memory::data_type::f32, memory::format_tag::ab);
    const memory::desc c_md({M, N}, memory::data_type::f32, memory::format_tag::ab);
    matmul::primitive_desc pd(eng, a_md, b_md, c_md);
    matmul prim(pd);
    const long long scratchpad_bytes
            = static_cast<long long>(pd.query_s64(query::memory_consumption_s64));

    memory a_mem(a_md, eng), b_mem(b_md, eng), c_mem(c_md, eng);
    const size_t a_elems = static_cast<size_t>(M) * K;
    const size_t b_elems = static_cast<size_t>(K) * N;
    const size_t c_elems = static_cast<size_t>(M) * N;
    float *a_ptr = static_cast<float *>(a_mem.get_data_handle());
    float *b_ptr = static_cast<float *>(b_mem.get_data_handle());
    float *c_ptr = static_cast<float *>(c_mem.get_data_handle());
    fill_deterministic(a_ptr, a_elems, 0x1234567u);
    fill_deterministic(b_ptr, b_elems, 0x89abcdefu);
    std::memset(c_ptr, 0, c_elems * sizeof(float));

    const uint64_t a_sum_before = checksum_f32(a_ptr, a_elems);
    const uint64_t b_sum_before = checksum_f32(b_ptr, b_elems);

    std::unordered_map<int, memory> args;
    args[DNNL_ARG_SRC] = a_mem;
    args[DNNL_ARG_WEIGHTS] = b_mem;
    args[DNNL_ARG_DST] = c_mem;

    for (int i = 0; i < 2; ++i) {
        prim.execute(strm, args);
        strm.wait();
    }
    std::vector<float> first_out(c_ptr, c_ptr + c_elems);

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
    const bool repeat_bitwise
            = std::memcmp(first_out.data(), c_ptr, c_elems * sizeof(float)) == 0;

    double max_abs = 0.0, max_rel = 0.0, max_ratio = 0.0;
    const double u = 1.0 / 16777216.0;
    const double abs_floor = 1e-30;
    bool finite = true;
    for (int64_t i = 0; i < M; ++i) {
        const float *arow = a_ptr + i * K;
        for (int64_t j = 0; j < N; ++j) {
            double acc = 0.0;
            double sum_abs = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                const double a = static_cast<double>(arow[k]);
                const double b = static_cast<double>(b_ptr[k * N + j]);
                acc += a * b;
                sum_abs += std::fabs(a * b);
            }
            const double got = static_cast<double>(c_ptr[i * N + j]);
            if (!std::isfinite(got)) finite = false;
            const double abs_err = std::fabs(got - acc);
            const double tol = 4.0 * static_cast<double>(K) * u * sum_abs + abs_floor;
            const double ratio = tol > 0.0 ? abs_err / tol : 0.0;
            const double rel = std::fabs(acc) > 1e-30 ? abs_err / std::fabs(acc) : 0.0;
            max_abs = std::max(max_abs, abs_err);
            max_rel = std::max(max_rel, rel);
            max_ratio = std::max(max_ratio, ratio);
        }
    }
    const bool inputs_unchanged = checksum_f32(a_ptr, a_elems) == a_sum_before
            && checksum_f32(b_ptr, b_elems) == b_sum_before;
    const bool correct = finite && inputs_unchanged && max_ratio <= 1.0;

    std::printf(
            "DEMO_RUN shape=%lldx%lld:%lldx%lld impl=%s scratchpad_bytes=%lld "
            "iters=%d min_ms=%.6f avg_ms=%.6f max_ms=%.6f max_abs=%.6g "
            "max_rel=%.6g max_tol_ratio=%.6g correctness=%s repeat_bitwise=%d "
            "inputs_unchanged=%d\n",
            (long long)M, (long long)K, (long long)K, (long long)N,
            pd.impl_info_str(), scratchpad_bytes, iters, best, total / iters,
            worst, max_abs, max_rel, max_ratio, correct ? "PASS" : "FAIL",
            repeat_bitwise ? 1 : 0, inputs_unchanged ? 1 : 0);
    return correct ? 0 : 1;
}

} // namespace

int main(int argc, char **argv) {
    if (argc >= 2 && std::strcmp(argv[1], "info") == 0) {
        print_info();
        return 0;
    }
    if (argc < 5) {
        std::fprintf(stderr,
                "usage:\n"
                "  project05_demo info\n"
                "  project05_demo run M K N [iters]\n");
        return 2;
    }
    if (std::strcmp(argv[1], "run") != 0) {
        std::fprintf(stderr, "invalid mode\n");
        return 2;
    }
    const int64_t M = std::strtoll(argv[2], nullptr, 10);
    const int64_t K = std::strtoll(argv[3], nullptr, 10);
    const int64_t N = std::strtoll(argv[4], nullptr, 10);
    const int iters = argc >= 6 ? std::atoi(argv[5]) : 10;
    if (M <= 0 || K <= 0 || N <= 0 || iters <= 0) return 2;
    try {
        print_info();
        return run_once(M, K, N, iters);
    } catch (const dnnl::error &e) {
        std::fprintf(stderr, "oneDNN error: %s\n", e.what());
        return 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
