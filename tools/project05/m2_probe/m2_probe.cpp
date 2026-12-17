#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "oneapi/dnnl/dnnl.hpp"

using namespace dnnl;

namespace {

constexpr double f32_unit_roundoff = 1.0 / 16777216.0; // 2^-24

void add_unique(std::vector<int64_t> &v, int64_t x, int64_t n) {
    if (x < 0 || x >= n) return;
    if (std::find(v.begin(), v.end(), x) == v.end()) v.push_back(x);
}

struct sample_set_t {
    std::vector<int64_t> rows;
    std::vector<int64_t> cols;
};

sample_set_t build_samples(int64_t M, int64_t N) {
    sample_set_t s;
    if (M * N <= 8192) {
        s.rows.resize(M);
        s.cols.resize(N);
        for (int64_t i = 0; i < M; ++i)
            s.rows[i] = i;
        for (int64_t j = 0; j < N; ++j)
            s.cols[j] = j;
        return s;
    }
    for (int64_t r : {int64_t(0), int64_t(1), int64_t(2), M / 2, M - 2, M - 1})
        add_unique(s.rows, r, M);
    for (int64_t c : {int64_t(0), int64_t(1), int64_t(2), int64_t(7),
                 int64_t(8), int64_t(15), int64_t(16), int64_t(31),
                 int64_t(32), int64_t(63), int64_t(64), int64_t(65), N / 2 - 1,
                 N / 2, N / 2 + 1, N - 65, N - 64, N - 63, N - 9, N - 8,
                 N - 2, N - 1, N % 64 - 1, N % 64, N % 64 + 1, N % 8 - 1,
                 N % 8, N % 8 + 1})
        add_unique(s.cols, c, N);
    uint64_t x = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < 12; ++i) {
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
        add_unique(s.cols, static_cast<int64_t>((x >> 32) % N), N);
    }
    return s;
}

struct verify_result_t {
    bool ok = true;
    int64_t sampled = 0;
    double max_abs = 0.0;
    double max_rel = 0.0;
    double max_tol_ratio = 0.0;
};

// Independent FP64 accumulation reference for sampled output elements.
verify_result_t verify_fp64(int64_t M, int64_t K, int64_t N, const float *A,
        int64_t a_row_stride, const float *B, int64_t b_row_stride,
        int64_t b_offset, const float *C, int64_t c_row_stride) {
    verify_result_t res;
    const auto samples = build_samples(M, N);
    const double tol_factor = 4.0 * static_cast<double>(K) * f32_unit_roundoff;
    for (int64_t i : samples.rows) {
        for (int64_t j : samples.cols) {
            double ref = 0.0;
            double sum_abs = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                const double a = static_cast<double>(A[i * a_row_stride + k]);
                const double b = static_cast<double>(
                        B[b_offset + k * b_row_stride + j]);
                const double p = a * b;
                ref += p;
                sum_abs += std::fabs(p);
            }
            const double got = static_cast<double>(C[i * c_row_stride + j]);
            const double abs_err = std::fabs(got - ref);
            const double rel_err = std::fabs(ref) > 1e-30
                    ? abs_err / std::fabs(ref)
                    : abs_err;
            const double tol = tol_factor * sum_abs + 1e-30;
            const double ratio = abs_err / tol;
            res.max_abs = std::max(res.max_abs, abs_err);
            res.max_rel = std::max(res.max_rel, rel_err);
            res.max_tol_ratio = std::max(res.max_tol_ratio, ratio);
            if (!(ratio <= 1.0)) res.ok = false;
            res.sampled++;
        }
    }
    return res;
}

void fill_random(std::vector<float> &v, float scale, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float &x : v)
        x = dist(rng) * scale;
}

float *ptr(memory &m) {
    return static_cast<float *>(m.get_data_handle());
}

bool same_bytes(const void *a, const void *b, size_t n) {
    return std::memcmp(a, b, n) == 0;
}

int run_reference(engine &eng, stream &strm, int64_t M, int64_t K, int64_t N,
        int mode) {
    const memory::desc a_md(
            {M, K}, memory::data_type::f32, memory::format_tag::ab);
    const memory::desc b_md(
            {K, N}, memory::data_type::f32, memory::format_tag::ab);
    const memory::desc c_md(
            {M, N}, memory::data_type::f32, memory::format_tag::ab);
    std::vector<float> a_data(static_cast<size_t>(M * K));
    std::vector<float> b_data(static_cast<size_t>(K * N));
    std::vector<float> c_data(static_cast<size_t>(M * N), -12345.0f);
    const float scale = mode == 2 ? 1e-3f : mode == 3 ? 1e2f : 1.0f;
    if (mode == 1) {
        std::fill(a_data.begin(), a_data.end(), 0.0f);
        std::fill(b_data.begin(), b_data.end(), 0.0f);
    } else {
        fill_random(a_data, scale, 0x12345678u);
        fill_random(b_data, scale, 0x9abcdef0u);
    }
    memory a_mem(a_md, eng, a_data.data());
    memory b_mem(b_md, eng, b_data.data());
    memory c_mem(c_md, eng, c_data.data());
    matmul::primitive_desc pd(eng, a_md, b_md, c_md);
    matmul prim(pd);
    std::unordered_map<int, memory> args;
    args[DNNL_ARG_SRC] = a_mem;
    args[DNNL_ARG_WEIGHTS] = b_mem;
    args[DNNL_ARG_DST] = c_mem;

    const std::vector<float> a_snapshot = a_data;
    const std::vector<float> b_snapshot = b_data;
    prim.execute(strm, args);
    strm.wait();
    verify_result_t vr = verify_fp64(M, K, N, a_data.data(), K,
            b_data.data(), N, 0, c_data.data(), N);
    const bool inputs_unchanged = same_bytes(a_snapshot.data(), a_data.data(),
            a_data.size() * sizeof(float))
            && same_bytes(b_snapshot.data(), b_data.data(),
                    b_data.size() * sizeof(float));
    bool repeat_pass = true;
    bool repeat_bitwise = true;
    double repeat_max_diff = 0.0;
    bool weight_change_pass = true;
    if (mode == 0) {
        const std::vector<float> c_first = c_data;
        std::fill(c_data.begin(), c_data.end(), -12345.0f);
        prim.execute(strm, args);
        strm.wait();
        const verify_result_t vr2 = verify_fp64(M, K, N, a_data.data(), K,
                b_data.data(), N, 0, c_data.data(), N);
        repeat_pass = vr2.ok;
        for (size_t i = 0; i < c_first.size(); ++i) {
            const double d = std::fabs(static_cast<double>(c_first[i])
                    - static_cast<double>(c_data[i]));
            repeat_max_diff = std::max(repeat_max_diff, d);
            if (d != 0.0) repeat_bitwise = false;
        }
        // New weights with the same primitive: must not reuse stale B copy.
        fill_random(b_data, 0.7f, 0x13579bdfu);
        std::memcpy(ptr(b_mem), b_data.data(), b_data.size() * sizeof(float));
        std::fill(c_data.begin(), c_data.end(), -12345.0f);
        prim.execute(strm, args);
        strm.wait();
        const verify_result_t vr3 = verify_fp64(M, K, N, a_data.data(), K,
                b_data.data(), N, 0, c_data.data(), N);
        weight_change_pass = vr3.ok;
        const bool b_unchanged_after = same_bytes(b_data.data(), ptr(b_mem),
                b_data.size() * sizeof(float));
        if (!b_unchanged_after) weight_change_pass = false;
    }
    const bool ok = vr.ok && inputs_unchanged && repeat_pass
            && weight_change_pass;
    std::printf("M2REF shape=%lldx%lld:%lldx%lld mode=%d status=%s "
                "sampled=%lld max_abs_err=%.6g max_rel_err=%.6g "
                "max_tol_ratio=%.6g inputs_unchanged=%d repeat_pass=%d "
                "repeat_bitwise=%d repeat_max_diff=%.6g weight_change_pass=%d\n",
            (long long)M, (long long)K, (long long)K, (long long)N, mode,
            ok ? "PASS" : "FAIL", (long long)vr.sampled, vr.max_abs,
            vr.max_rel, vr.max_tol_ratio, inputs_unchanged ? 1 : 0,
            repeat_pass ? 1 : 0, repeat_bitwise ? 1 : 0, repeat_max_diff,
            weight_change_pass ? 1 : 0);
    return ok ? 0 : 1;
}

int run_strided(engine &eng, stream &strm, int64_t M, int64_t K, int64_t N,
        int64_t pad) {
    bool all_ok = true;
    for (int part = 0; part < 3; ++part) {
        const int64_t a_lb = K + (part == 0 ? pad : 0);
        const int64_t b_lb = N + (part == 1 ? pad : 0);
        const int64_t c_lb = N + (part == 2 ? pad : 0);
        const memory::desc a_md({M, K}, memory::data_type::f32,
                memory::dims{a_lb, 1});
        const memory::desc b_md({K, N}, memory::data_type::f32,
                memory::dims{b_lb, 1});
        const memory::desc c_md({M, N}, memory::data_type::f32,
                memory::dims{c_lb, 1});
        std::vector<float> a_data(static_cast<size_t>(M * a_lb), 777.0f);
        std::vector<float> b_data(static_cast<size_t>(K * b_lb), 777.0f);
        std::vector<float> c_data(static_cast<size_t>(M * c_lb), -12345.0f);
        std::vector<float> a_tmp(static_cast<size_t>(M * K));
        std::vector<float> b_tmp(static_cast<size_t>(K * N));
        fill_random(a_tmp, 1.0f, 0x2468ace0u);
        fill_random(b_tmp, 1.0f, 0x0f1e2d3cu);
        for (int64_t i = 0; i < M; ++i)
            for (int64_t k = 0; k < K; ++k)
                a_data[i * a_lb + k] = a_tmp[i * K + k];
        for (int64_t k = 0; k < K; ++k)
            for (int64_t j = 0; j < N; ++j)
                b_data[k * b_lb + j] = b_tmp[k * N + j];
        const std::vector<float> a_snapshot = a_data;
        const std::vector<float> b_snapshot = b_data;
        const char *part_name = part == 0 ? "A" : part == 1 ? "B" : "C";
        try {
            memory a_mem(a_md, eng, a_data.data());
            memory b_mem(b_md, eng, b_data.data());
            memory c_mem(c_md, eng, c_data.data());
            matmul::primitive_desc pd(eng, a_md, b_md, c_md);
            matmul prim(pd);
            std::unordered_map<int, memory> args;
            args[DNNL_ARG_SRC] = a_mem;
            args[DNNL_ARG_WEIGHTS] = b_mem;
            args[DNNL_ARG_DST] = c_mem;
            prim.execute(strm, args);
            strm.wait();
            const verify_result_t vr = verify_fp64(M, K, N, a_data.data(),
                    a_lb, b_data.data(), b_lb, 0, c_data.data(), c_lb);
            const bool unchanged = same_bytes(a_snapshot.data(),
                    a_data.data(), a_data.size() * sizeof(float))
                    && same_bytes(b_snapshot.data(), b_data.data(),
                            b_data.size() * sizeof(float));
            const bool ok = vr.ok && unchanged;
            all_ok = all_ok && ok;
            std::printf("M2STRIDE part=%s shape=%lldx%lld:%lldx%lld pad=%lld "
                        "status=%s sampled=%lld max_tol_ratio=%.6g "
                        "inputs_unchanged=%d\n",
                    part_name, (long long)M, (long long)K, (long long)K,
                    (long long)N, (long long)pad, ok ? "PASS" : "FAIL",
                    (long long)vr.sampled, vr.max_tol_ratio,
                    unchanged ? 1 : 0);
        } catch (const dnnl::error &e) {
            std::printf("M2STRIDE part=%s shape=%lldx%lld:%lldx%lld pad=%lld "
                        "status=REJECTED code=%d msg=%s\n",
                    part_name, (long long)M, (long long)K, (long long)K,
                    (long long)N, (long long)pad, (int)e.status, e.what());
        }
    }
    return all_ok ? 0 : 1;
}

int run_offset(engine &eng, stream &strm, int64_t M, int64_t K, int64_t N) {
    bool all_ok = true;
    for (int part = 0; part < 3; ++part) {
        const int64_t a_extra = part == 0 ? 4 : 0;
        const int64_t b_extra = part == 1 ? 4 : 0;
        const int64_t c_extra = part == 2 ? 4 : 0;
        const memory::desc a_base_md({M + a_extra, K}, memory::data_type::f32,
                memory::format_tag::ab);
        const memory::desc b_base_md({K + b_extra, N}, memory::data_type::f32,
                memory::format_tag::ab);
        const memory::desc c_base_md({M + c_extra, N}, memory::data_type::f32,
                memory::format_tag::ab);
        const memory::desc a_md = a_extra
                ? a_base_md.submemory_desc({M, K}, {4, 0})
                : memory::desc({M, K}, memory::data_type::f32,
                        memory::format_tag::ab);
        const memory::desc b_md = b_extra
                ? b_base_md.submemory_desc({K, N}, {4, 0})
                : memory::desc({K, N}, memory::data_type::f32,
                        memory::format_tag::ab);
        const memory::desc c_md = c_extra
                ? c_base_md.submemory_desc({M, N}, {4, 0})
                : memory::desc({M, N}, memory::data_type::f32,
                        memory::format_tag::ab);
        std::vector<float> a_storage(static_cast<size_t>((M + a_extra) * K),
                555.0f);
        std::vector<float> b_storage(static_cast<size_t>((K + b_extra) * N),
                555.0f);
        std::vector<float> c_storage(static_cast<size_t>((M + c_extra) * N),
                -12345.0f);
        float *a_base = a_storage.data() + (a_extra ? 4 * K : 0);
        float *b_base = b_storage.data() + (b_extra ? 4 * N : 0);
        float *c_base = c_storage.data() + (c_extra ? 4 * N : 0);
        {
            std::vector<float> tmp(static_cast<size_t>(M * K));
            fill_random(tmp, 1.0f, 0x11112222u);
            std::memcpy(a_base, tmp.data(), tmp.size() * sizeof(float));
        }
        {
            std::vector<float> tmp(static_cast<size_t>(K * N));
            fill_random(tmp, 1.0f, 0x33334444u);
            std::memcpy(b_base, tmp.data(), tmp.size() * sizeof(float));
        }
        const char *part_name = part == 0 ? "A" : part == 1 ? "B" : "C";
        try {
            memory a_mem(a_md, eng, a_storage.data());
            memory b_mem(b_md, eng, b_storage.data());
            memory c_mem(c_md, eng, c_storage.data());
            matmul::primitive_desc pd(eng, a_md, b_md, c_md);
            matmul prim(pd);
            std::unordered_map<int, memory> args;
            args[DNNL_ARG_SRC] = a_mem;
            args[DNNL_ARG_WEIGHTS] = b_mem;
            args[DNNL_ARG_DST] = c_mem;
            prim.execute(strm, args);
            strm.wait();
            const int64_t a_off = a_extra ? 4 * K : 0;
            const int64_t b_off = b_extra ? 4 * N : 0;
            const verify_result_t vr = verify_fp64(M, K, N, a_base, K, b_base,
                    N, 0, c_base, N);
            std::printf("M2OFFSET part=%s shape=%lldx%lld:%lldx%lld "
                        "status=%s sampled=%lld max_tol_ratio=%.6g a_off=%lld "
                        "b_off=%lld\n",
                    part_name, (long long)M, (long long)K, (long long)K,
                    (long long)N, vr.ok ? "PASS" : "FAIL",
                    (long long)vr.sampled, vr.max_tol_ratio,
                    (long long)a_off, (long long)b_off);
            all_ok = all_ok && vr.ok;
        } catch (const dnnl::error &e) {
            std::printf("M2OFFSET part=%s shape=%lldx%lld:%lldx%lld "
                        "status=REJECTED code=%d msg=%s\n",
                    part_name, (long long)M, (long long)K, (long long)K,
                    (long long)N, (int)e.status, e.what());
        }
    }
    return all_ok ? 0 : 1;
}

#ifdef _WIN32
int run_guard(engine &eng, stream &strm, int64_t M, int64_t K, int64_t N) {
    const size_t page = 4096;
    const size_t b_bytes = static_cast<size_t>(K) * static_cast<size_t>(N)
            * sizeof(float);
    const size_t data_pages = (b_bytes + page - 1) / page;
    const size_t reserve_bytes = (data_pages + 2) * page;
    void *base = VirtualAlloc(
            nullptr, reserve_bytes, MEM_RESERVE, PAGE_NOACCESS);
    if (!base) {
        std::printf("M2GUARD shape=%lldx%lld:%lldx%lld status=FAIL "
                    "msg=VirtualAlloc_reserve\n",
                (long long)M, (long long)K, (long long)K, (long long)N);
        return 1;
    }
    char *committed = static_cast<char *>(base) + page;
    void *ok = VirtualAlloc(committed, data_pages * page, MEM_COMMIT,
            PAGE_READWRITE);
    if (!ok) {
        VirtualFree(base, 0, MEM_RELEASE);
        std::printf("M2GUARD shape=%lldx%lld:%lldx%lld status=FAIL "
                    "msg=VirtualAlloc_commit\n",
                (long long)M, (long long)K, (long long)K, (long long)N);
        return 1;
    }
    char *guard_page = committed + data_pages * page;
    char *b_start = guard_page - b_bytes;
    const size_t prefix = static_cast<size_t>(b_start - committed);
    std::memset(committed, 0xA5, prefix);
    float *B = reinterpret_cast<float *>(b_start);
    const memory::desc a_md(
            {M, K}, memory::data_type::f32, memory::format_tag::ab);
    const memory::desc b_md(
            {K, N}, memory::data_type::f32, memory::format_tag::ab);
    const memory::desc c_md(
            {M, N}, memory::data_type::f32, memory::format_tag::ab);
    std::vector<float> a_data(static_cast<size_t>(M * K));
    std::vector<float> c_data(static_cast<size_t>(M * N), -12345.0f);
    fill_random(a_data, 1.0f, 0x55556666u);
    std::vector<float> b_tmp(static_cast<size_t>(K * N));
    fill_random(b_tmp, 1.0f, 0x77778888u);
    std::memcpy(B, b_tmp.data(), b_bytes);
    int rc = 0;
    {
        memory a_mem(a_md, eng, a_data.data());
        memory b_mem(b_md, eng, B);
        memory c_mem(c_md, eng, c_data.data());
        matmul::primitive_desc pd(eng, a_md, b_md, c_md);
        matmul prim(pd);
        std::unordered_map<int, memory> args;
        args[DNNL_ARG_SRC] = a_mem;
        args[DNNL_ARG_WEIGHTS] = b_mem;
        args[DNNL_ARG_DST] = c_mem;
        prim.execute(strm, args);
        strm.wait();
        const verify_result_t vr = verify_fp64(M, K, N, a_data.data(), K, B,
                N, 0, c_data.data(), N);
        bool prefix_ok = true;
        for (size_t i = 0; i < prefix; ++i)
            if (static_cast<unsigned char>(committed[i]) != 0xA5) {
                prefix_ok = false;
                break;
            }
        const bool b_ok = same_bytes(B, b_tmp.data(), b_bytes);
        const bool ok_all = vr.ok && prefix_ok && b_ok;
        std::printf("M2GUARD shape=%lldx%lld:%lldx%lld status=%s sampled=%lld "
                    "max_tol_ratio=%.6g prefix_canary_ok=%d weights_unchanged=%d "
                    "prefix_bytes=%lld b_bytes=%lld\n",
                (long long)M, (long long)K, (long long)K, (long long)N,
                ok_all ? "PASS" : "FAIL", (long long)vr.sampled,
                vr.max_tol_ratio, prefix_ok ? 1 : 0, b_ok ? 1 : 0,
                (long long)prefix, (long long)b_bytes);
        rc = ok_all ? 0 : 1;
    }
    VirtualFree(base, 0, MEM_RELEASE);
    return rc;
}
#endif

void usage() {
    std::fprintf(stderr,
            "usage:\n"
            "  m2_probe reference M K N [mode:0=random+repeat+change,1=zeros,2=small,3=large]\n"
            "  m2_probe guard M K N\n"
            "  m2_probe strided M K N [pad]\n"
            "  m2_probe offset M K N\n");
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 5) {
        usage();
        return 2;
    }
    engine eng(engine::kind::cpu, 0);
    stream strm(eng);
    const std::string mode = argv[1];
    const int64_t M = std::strtoll(argv[2], nullptr, 10);
    const int64_t K = std::strtoll(argv[3], nullptr, 10);
    const int64_t N = std::strtoll(argv[4], nullptr, 10);
    if (M <= 0 || K <= 0 || N <= 0) {
        usage();
        return 2;
    }
    try {
        if (mode == "reference") {
            const int ref_mode = argc >= 6 ? std::atoi(argv[5]) : 0;
            return run_reference(eng, strm, M, K, N, ref_mode);
        }
        if (mode == "guard") {
#ifdef _WIN32
            return run_guard(eng, strm, M, K, N);
#else
            std::fprintf(stderr, "guard mode requires Windows\n");
            return 2;
#endif
        }
        if (mode == "strided") {
            const int64_t pad = argc >= 6 ? std::strtoll(argv[5], nullptr, 10)
                                         : 32;
            return run_strided(eng, strm, M, K, N, pad);
        }
        if (mode == "offset") {
            return run_offset(eng, strm, M, K, N);
        }
    } catch (const dnnl::error &e) {
        std::printf("M2PROBE mode=%s shape=%lldx%lld:%lldx%lld status=ERROR "
                    "code=%d msg=%s\n",
                mode.c_str(), (long long)M, (long long)K, (long long)K,
                (long long)N, (int)e.status, e.what());
        return 1;
    }
    usage();
    return 2;
}
