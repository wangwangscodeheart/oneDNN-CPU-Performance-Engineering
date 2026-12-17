#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(_MSC_VER) || defined(__GNUC__) || defined(__clang__)
#include <xmmintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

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
// Tolerance: |C - ref| <= 4 * K * u * sum_k |A_ik * B_kj| + abs_floor,
// where u = 2^-24 is the FP32 unit roundoff. The additive floor is 1e-30 for
// normal-valued tests; subnormal-focused tests pass a floor derived from
// FP32 denormal resolution (4 * K * denorm_min) so that the test stays strict.
verify_result_t verify_fp64(int64_t M, int64_t K, int64_t N, const float *A,
        int64_t a_row_stride, const float *B, int64_t b_row_stride,
        int64_t b_offset, const float *C, int64_t c_row_stride,
        double abs_floor = 1e-30) {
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
            const double tol = tol_factor * sum_abs + abs_floor;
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

void fill_range(std::vector<float> &v, float lo, float hi, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (float &x : v)
        x = dist(rng);
}

unsigned get_mxcsr() {
#if defined(_MSC_VER) || defined(__GNUC__) || defined(__clang__)
    return _mm_getcsr();
#else
    return 0;
#endif
}

struct barrier_t {
    std::mutex m;
    std::condition_variable cv;
    int ready = 0;
    bool go = false;
    int expected = 0;

    explicit barrier_t(int n) : expected(n) {}

    bool arrive_and_wait(int timeout_ms) {
        std::unique_lock<std::mutex> lk(m);
        ready++;
        if (ready == expected) cv.notify_all();
        return cv.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                [&] { return go; });
    }
    bool release(int timeout_ms) {
        std::unique_lock<std::mutex> lk(m);
        if (!cv.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                    [&] { return ready == expected; }))
            return false;
        go = true;
        cv.notify_all();
        return true;
    }
};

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
    } else if (mode >= 0 && mode <= 3) {
        fill_random(a_data, scale, 0x12345678u);
        fill_random(b_data, scale, 0x9abcdef0u);
    } else if (mode == 4) {
        fill_random(a_data, 1.0f, 0x12345678u);
        std::fill(b_data.begin(), b_data.end(), 0.0f);
        const int64_t d = std::min(K, N);
        for (int64_t k = 0; k < d; ++k)
            b_data[static_cast<size_t>(k * N + k)] = 1.0f;
    } else if (mode == 5) {
        fill_range(a_data, 0.1f, 1.0f, 0x12345678u);
        fill_range(b_data, 0.1f, 1.0f, 0x9abcdef0u);
    } else if (mode == 6) {
        fill_range(a_data, -1.0f, -0.1f, 0x12345678u);
        fill_range(b_data, -1.0f, -0.1f, 0x9abcdef0u);
    } else if (mode == 7) {
        for (int64_t i = 0; i < M; ++i)
            for (int64_t k = 0; k < K; ++k) {
                const float s = ((i + k) & 1) ? 1.0f : -1.0f;
                a_data[static_cast<size_t>(i * K + k)]
                        = s * (0.25f + 0.001f * ((i * 7 + k * 3) % 17));
            }
        for (int64_t k = 0; k < K; ++k)
            for (int64_t j = 0; j < N; ++j)
                b_data[static_cast<size_t>(k * N + j)]
                        = float(((k * 5 + j * 3) % 7) - 3) * 0.125f;
    } else if (mode == 8) {
        for (int64_t i = 0; i < M; ++i)
            for (int64_t k = 0; k < K; ++k)
                a_data[static_cast<size_t>(i * K + k)]
                        = 1.0f + 0.125f * float(i % 4);
        for (int64_t k = 0; k < K; ++k)
            for (int64_t j = 0; j < N; ++j)
                b_data[static_cast<size_t>(k * N + j)]
                        = ((k & 1) ? -1.0f : 1.0f)
                        * (1.0f + 0.0005f * float((k + j) % 11));
    } else if (mode == 9) {
        // Subnormal A inputs times normal-magnitude B; products and sum are
        // normal-valued, so DAZ/FTZ flushing of A is detectable.
        for (int64_t i = 0; i < M; ++i)
            for (int64_t k = 0; k < K; ++k) {
                const float sub = std::ldexp(
                        1.3f + 0.1f * float(k % 5), -133);
                a_data[static_cast<size_t>(i * K + k)]
                        = ((i + k) & 1) ? -sub : sub;
            }
        for (int64_t k = 0; k < K; ++k)
            for (int64_t j = 0; j < N; ++j)
                b_data[static_cast<size_t>(k * N + j)]
                        = 1.0e4f * (0.5f + 0.1f * float((k + j) % 7));
    } else if (mode == 10) {
        // Normal inputs whose products and/or accumulation cross the FP32
        // subnormal range.
        for (int64_t i = 0; i < M; ++i)
            for (int64_t k = 0; k < K; ++k)
                a_data[static_cast<size_t>(i * K + k)]
                        = (((i + k) & 1) ? -1.0f : 1.0f) * 1.5e-20f
                        * (0.5f + 0.1f * float((i * 3 + k) % 5));
        for (int64_t k = 0; k < K; ++k)
            for (int64_t j = 0; j < N; ++j)
                b_data[static_cast<size_t>(k * N + j)]
                        = (((k + j) & 1) ? -1.0f : 1.0f) * 1.5e-20f
                        * (0.5f + 0.1f * float((k * 5 + j) % 5));
    } else if (mode == 11) {
        // Non-finite and extreme rows with strictly positive weights.
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        const float inf_v = std::numeric_limits<float>::infinity();
        for (int64_t k = 0; k < K; ++k)
            for (int64_t j = 0; j < N; ++j)
                b_data[static_cast<size_t>(k * N + j)]
                        = 0.5f + 0.001f * float((k * 3 + j) % 11);
        for (int64_t i = 0; i < M; ++i) {
            const int pat = int(i % 8);
            for (int64_t k = 0; k < K; ++k) {
                float v = 0.0f;
                switch (pat) {
                    case 0:
                        v = 0.5f + 0.001f * float((i * 3 + k) % 11);
                        break;
                    case 1: v = (k == K / 2) ? nan_v : 0.25f; break;
                    case 2: v = (k == K / 3) ? inf_v : 0.25f; break;
                    case 3: v = (k == K / 5) ? -inf_v : 0.25f; break;
                    case 4: v = 0.0f; break;
                    case 5:
                        v = ((k & 1) ? -1.0f : 1.0f)
                                * std::ldexp(1.3f + 0.1f * float(k % 5), -133);
                        break;
                    case 6:
                        v = ((k & 1) ? -1.0f : 1.0f)
                                * (1.0f + 0.001f * float(k % 7));
                        break;
                    default:
                        v = ((k & 1) ? -1.0f : 1.0f) * 1.0e17f
                                * (0.5f + 0.001f * float(k % 5));
                        break;
                }
                a_data[static_cast<size_t>(i * K + k)] = v;
            }
        }
    } else {
        std::printf("M2REF shape=%lldx%lld:%lldx%lld mode=%d status=FAIL "
                    "msg=unknown_mode\n",
                (long long)M, (long long)K, (long long)K, (long long)N, mode);
        return 1;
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
    const double denorm_min = double(std::numeric_limits<float>::denorm_min());
    const double default_floor = 1e-30;
    const double subnormal_floor = 4.0 * double(K) * denorm_min;
    verify_result_t vr;
    bool nonfinite_ok = true;
    int64_t nonfinite_checked = 0;
    double tol_floor = default_floor;
    if (mode == 9 || mode == 10) tol_floor = subnormal_floor;
    if (mode == 11) {
        // All M*N outputs are checked. Rows 1/2/3 must be all-NaN/all-+Inf/
        // all--Inf respectively; other rows are finite and checked vs FP64.
        tol_floor = subnormal_floor;
        const double tol_factor
                = 4.0 * double(K) * f32_unit_roundoff;
        for (int64_t i = 0; i < M; ++i) {
            const int pat = int(i % 8);
            for (int64_t j = 0; j < N; ++j) {
                const float got_f = c_data[static_cast<size_t>(i * N + j)];
                if (pat == 1) {
                    if (!std::isnan(got_f)) nonfinite_ok = false;
                    nonfinite_checked++;
                    continue;
                }
                if (pat == 2) {
                    if (!(std::isinf(got_f) && got_f > 0))
                        nonfinite_ok = false;
                    nonfinite_checked++;
                    continue;
                }
                if (pat == 3) {
                    if (!(std::isinf(got_f) && got_f < 0))
                        nonfinite_ok = false;
                    nonfinite_checked++;
                    continue;
                }
                double ref = 0.0;
                double sum_abs = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    const double a
                            = double(a_data[static_cast<size_t>(i * K + k)]);
                    const double b
                            = double(b_data[static_cast<size_t>(k * N + j)]);
                    const double p = a * b;
                    ref += p;
                    sum_abs += std::fabs(p);
                }
                if (!std::isfinite(got_f)) {
                    nonfinite_ok = false;
                    continue;
                }
                const double got = double(got_f);
                const double abs_err = std::fabs(got - ref);
                const double rel_err = std::fabs(ref) > 1e-30
                        ? abs_err / std::fabs(ref)
                        : abs_err;
                const double tol = tol_factor * sum_abs + tol_floor;
                const double ratio = abs_err / tol;
                vr.max_abs = std::max(vr.max_abs, abs_err);
                vr.max_rel = std::max(vr.max_rel, rel_err);
                vr.max_tol_ratio = std::max(vr.max_tol_ratio, ratio);
                if (!(ratio <= 1.0)) vr.ok = false;
                vr.sampled++;
            }
        }
    } else {
        vr = verify_fp64(M, K, N, a_data.data(), K, b_data.data(), N, 0,
                c_data.data(), N, tol_floor);
    }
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
    const bool ok = vr.ok && nonfinite_ok && inputs_unchanged && repeat_pass
            && weight_change_pass;
    std::printf("M2REF shape=%lldx%lld:%lldx%lld mode=%d status=%s "
                "sampled=%lld max_abs_err=%.6g max_rel_err=%.6g "
                "max_tol_ratio=%.6g inputs_unchanged=%d repeat_pass=%d "
                "repeat_bitwise=%d repeat_max_diff=%.6g weight_change_pass=%d "
                "tol_floor=%.6g nonfinite_checked=%lld mxcsr=0x%x\n",
            (long long)M, (long long)K, (long long)K, (long long)N, mode,
            ok ? "PASS" : "FAIL", (long long)vr.sampled, vr.max_abs,
            vr.max_rel, vr.max_tol_ratio, inputs_unchanged ? 1 : 0,
            repeat_pass ? 1 : 0, repeat_bitwise ? 1 : 0, repeat_max_diff,
            weight_change_pass ? 1 : 0, tol_floor,
            (long long)nonfinite_checked, get_mxcsr());
    return ok ? 0 : 1;
}

int run_strided(engine &eng, stream &strm, int64_t M, int64_t K, int64_t N,
        int64_t pad) {
    bool all_ok = true;
    for (int part = 0; part < 4; ++part) {
        const int64_t a_lb = K + ((part == 0 || part == 3) ? pad : 0);
        const int64_t b_lb = N + ((part == 1 || part == 3) ? pad : 0);
        const int64_t c_lb = N + ((part == 2 || part == 3) ? pad : 0);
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
        const char *part_name = part == 0   ? "A"
                : part == 1                 ? "B"
                : part == 2                 ? "C"
                                            : "ALL";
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
            int64_t c_padding_modified = 0;
            if (c_lb > N) {
                for (int64_t i = 0; i < M; ++i)
                    for (int64_t j = N; j < c_lb; ++j)
                        if (c_data[static_cast<size_t>(i * c_lb + j)]
                                != -12345.0f)
                            c_padding_modified++;
            }
            const bool ok = vr.ok && unchanged;
            all_ok = all_ok && ok;
            std::printf("M2STRIDE part=%s shape=%lldx%lld:%lldx%lld pad=%lld "
                        "status=%s sampled=%lld max_tol_ratio=%.6g "
                        "inputs_unchanged=%d c_padding_modified=%lld\n",
                    part_name, (long long)M, (long long)K, (long long)K,
                    (long long)N, (long long)pad, ok ? "PASS" : "FAIL",
                    (long long)vr.sampled, vr.max_tol_ratio,
                    unchanged ? 1 : 0, (long long)c_padding_modified);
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

memory::desc make_md2(int64_t rows, int64_t cols, int64_t ld) {
    if (ld == cols)
        return memory::desc(
                {rows, cols}, memory::data_type::f32, memory::format_tag::ab);
    return memory::desc({rows, cols}, memory::data_type::f32,
            memory::dims{ld, 1});
}

int run_unaligned(engine &eng, stream &strm, int64_t M, int64_t K, int64_t N,
        int64_t offset_elems) {
    if (offset_elems < 0) return 2;
    const size_t a_alloc = static_cast<size_t>(M * K + offset_elems + 8);
    const size_t b_alloc = static_cast<size_t>(K * N + offset_elems + 8);
    const size_t c_alloc = static_cast<size_t>(M * N + offset_elems + 8);
    std::vector<float> a_buf(a_alloc), b_buf(b_alloc), c_buf(c_alloc);
    float *A = a_buf.data() + offset_elems;
    float *B = b_buf.data() + offset_elems;
    float *C = c_buf.data() + offset_elems;
    fill_random(a_buf, 1.0f, 0x11121314u);
    fill_random(b_buf, 1.0f, 0x15161718u);
    std::fill(c_buf.begin(), c_buf.end(), -12345.0f);
    const auto a_snap = a_buf;
    const auto b_snap = b_buf;
    const memory::desc a_md(
            {M, K}, memory::data_type::f32, memory::format_tag::ab);
    const memory::desc b_md(
            {K, N}, memory::data_type::f32, memory::format_tag::ab);
    const memory::desc c_md(
            {M, N}, memory::data_type::f32, memory::format_tag::ab);
    memory a_mem(a_md, eng, A);
    memory b_mem(b_md, eng, B);
    memory c_mem(c_md, eng, C);
    matmul::primitive_desc pd(eng, a_md, b_md, c_md);
    matmul prim(pd);
    std::unordered_map<int, memory> args;
    args[DNNL_ARG_SRC] = a_mem;
    args[DNNL_ARG_WEIGHTS] = b_mem;
    args[DNNL_ARG_DST] = c_mem;
    prim.execute(strm, args);
    strm.wait();
    const verify_result_t vr
            = verify_fp64(M, K, N, A, K, B, N, 0, C, N);
    const bool unchanged
            = same_bytes(a_snap.data(), a_buf.data(),
                      a_buf.size() * sizeof(float))
            && same_bytes(b_snap.data(), b_buf.data(),
                    b_buf.size() * sizeof(float));
    const bool ok = vr.ok && unchanged;
    std::printf("M3UNALIGNED shape=%lldx%lld:%lldx%lld offset_elems=%lld "
                "ptr_mod64=%llu status=%s sampled=%lld max_tol_ratio=%.6g "
                "inputs_unchanged=%d\n",
            (long long)M, (long long)K, (long long)K, (long long)N,
            (long long)offset_elems, (unsigned long long)(uintptr_t(B) % 64),
            ok ? "PASS" : "FAIL", (long long)vr.sampled, vr.max_tol_ratio,
            unchanged ? 1 : 0);
    return ok ? 0 : 1;
}

int run_config(engine &eng, int64_t M, int64_t K, int64_t N) {
    const memory::desc a_md(
            {M, K}, memory::data_type::f32, memory::format_tag::ab);
    const memory::desc b_md(
            {K, N}, memory::data_type::f32, memory::format_tag::ab);
    const memory::desc c_md(
            {M, N}, memory::data_type::f32, memory::format_tag::ab);
    matmul::primitive_desc pd(eng, a_md, b_md, c_md);
    const long long sp_bytes
            = (long long)pd.query_s64(query::memory_consumption_s64);
    std::printf("M3CONFIG shape=%lldx%lld:%lldx%lld scratchpad_bytes=%lld "
                "impl=%s\n",
            (long long)M, (long long)K, (long long)K, (long long)N, sp_bytes,
            pd.impl_info_str());
    return 0;
}

int run_pd_threads(engine &eng, stream &strm, int64_t M, int64_t K, int64_t N,
        const std::vector<int> &threads) {
    const memory::desc a_md(
            {M, K}, memory::data_type::f32, memory::format_tag::ab);
    const memory::desc b_md(
            {K, N}, memory::data_type::f32, memory::format_tag::ab);
    const memory::desc c_md(
            {M, N}, memory::data_type::f32, memory::format_tag::ab);
    std::vector<float> a_data(static_cast<size_t>(M * K));
    std::vector<float> b_data(static_cast<size_t>(K * N));
    std::vector<float> c_data(static_cast<size_t>(M * N), -12345.0f);
    fill_random(a_data, 1.0f, 0x22232425u);
    fill_random(b_data, 1.0f, 0x26272829u);
    const auto a_snap = a_data;
    const auto b_snap = b_data;
    matmul::primitive_desc pd(eng, a_md, b_md, c_md);
    matmul prim(pd);
    const size_t sp_bytes
            = static_cast<size_t>(pd.query_s64(query::memory_consumption_s64));
    int create_threads = 1;
#ifdef _OPENMP
    create_threads = omp_get_max_threads();
#endif
    std::printf("M3PDTHREADS_CREATE shape=%lldx%lld:%lldx%lld "
                "create_threads=%d scratchpad_bytes=%zu impl=%s\n",
            (long long)M, (long long)K, (long long)K, (long long)N,
            create_threads, sp_bytes, pd.impl_info_str());
    memory a_mem(a_md, eng, a_data.data());
    memory b_mem(b_md, eng, b_data.data());
    memory c_mem(c_md, eng, c_data.data());
    std::unordered_map<int, memory> args;
    args[DNNL_ARG_SRC] = a_mem;
    args[DNNL_ARG_WEIGHTS] = b_mem;
    args[DNNL_ARG_DST] = c_mem;
    bool all_ok = true;
    int old_threads = create_threads;
    for (int t : threads) {
        if (t < 1) continue;
        int active = 1;
#ifdef _OPENMP
        omp_set_num_threads(t);
        active = omp_get_max_threads();
#else
        if (t != 1) {
            std::printf("M3PDTHREADS threads=%d active_threads=1 "
                        "status=SKIP_NO_OPENMP\n",
                    t);
            continue;
        }
#endif
        std::fill(c_data.begin(), c_data.end(), -9999.0f);
        prim.execute(strm, args);
        strm.wait();
        const verify_result_t vr
                = verify_fp64(M, K, N, a_data.data(), K, b_data.data(), N, 0,
                        c_data.data(), N);
        const bool inputs_unchanged
                = same_bytes(a_snap.data(), a_data.data(),
                          a_data.size() * sizeof(float))
                && same_bytes(b_snap.data(), b_data.data(),
                        b_data.size() * sizeof(float));
        const bool ok = vr.ok && inputs_unchanged;
        all_ok = all_ok && ok;
        std::printf("M3PDTHREADS threads=%d active_threads=%d threads_used=%d "
                    "status=%s sampled=%lld max_tol_ratio=%.6g "
                    "inputs_unchanged=%d\n",
                t, active, std::min(active, create_threads),
                ok ? "PASS" : "FAIL", (long long)vr.sampled,
                vr.max_tol_ratio, inputs_unchanged ? 1 : 0);
    }
#ifdef _OPENMP
    omp_set_num_threads(old_threads);
#endif
    return all_ok ? 0 : 1;
}

#ifdef _WIN32
struct guard_buf_t {
    void *base = nullptr;
    char *committed = nullptr;
    char *start = nullptr;
    char *alloc_end = nullptr;
    size_t bytes = 0;
    size_t prefix = 0;
    size_t tail = 0;
};

bool alloc_guard_buf(guard_buf_t &g, size_t bytes, bool edge_start) {
    const size_t page = 4096;
    if (bytes == 0) return false;
    const size_t data_pages = (bytes + page - 1) / page;
    const size_t reserve_bytes = (data_pages + 2) * page;
    void *base = VirtualAlloc(
            nullptr, reserve_bytes, MEM_RESERVE, PAGE_NOACCESS);
    if (!base) return false;
    char *committed = static_cast<char *>(base) + page;
    if (!VirtualAlloc(committed, data_pages * page, MEM_COMMIT,
                PAGE_READWRITE)) {
        VirtualFree(base, 0, MEM_RELEASE);
        return false;
    }
    char *alloc_end = committed + data_pages * page;
    g = {};
    g.base = base;
    g.committed = committed;
    g.alloc_end = alloc_end;
    g.bytes = bytes;
    if (edge_start) {
        g.start = committed;
        g.prefix = 0;
        g.tail = static_cast<size_t>(alloc_end - (g.start + bytes));
    } else {
        g.start = alloc_end - bytes;
        g.prefix = static_cast<size_t>(g.start - committed);
        g.tail = 0;
    }
    if (g.prefix > 0) std::memset(committed, 0xA5, g.prefix);
    if (g.tail > 0) std::memset(g.start + bytes, 0xA5, g.tail);
    return true;
}

void free_guard_buf(guard_buf_t &g) {
    if (g.base) VirtualFree(g.base, 0, MEM_RELEASE);
    g = {};
}

bool guard_prefix_ok(const guard_buf_t &g) {
    for (size_t i = 0; i < g.prefix; ++i)
        if (static_cast<unsigned char>(g.committed[i]) != 0xA5) return false;
    return true;
}

bool guard_tail_ok(const guard_buf_t &g) {
    for (size_t i = 0; i < g.tail; ++i)
        if (static_cast<unsigned char>(g.start[g.bytes + i]) != 0xA5)
            return false;
    return true;
}

int run_guard(engine &eng, stream &strm, int64_t M, int64_t K, int64_t N,
        const std::string &target, const std::string &edge, int64_t pad) {
    if (edge != "end" && edge != "start") {
        std::fprintf(stderr, "invalid edge: %s\n", edge.c_str());
        return 2;
    }
    if (!(target == "A" || target == "B" || target == "C") || pad < 0) {
        std::fprintf(stderr, "invalid guard target/pad\n");
        return 2;
    }
    const bool is_a = target == "A";
    const bool is_b = target == "B";
    const bool is_c = target == "C";
    int64_t a_lb = K, b_lb = N, c_lb = N;
    if (pad > 0) {
        if (is_a) a_lb += pad;
        else if (is_b) b_lb += pad;
        else c_lb += pad;
    }
    const memory::desc a_md = make_md2(M, K, a_lb);
    const memory::desc b_md = make_md2(K, N, b_lb);
    const memory::desc c_md = make_md2(M, N, c_lb);
    const size_t layout_bytes = static_cast<size_t>(
            is_a ? a_md.get_size() : is_b ? b_md.get_size() : c_md.get_size());
    guard_buf_t g;
    if (!alloc_guard_buf(g, layout_bytes, edge == "start")) {
        std::printf("M2GUARD shape=%lldx%lld:%lldx%lld target=%s edge=%s "
                    "status=FAIL msg=VirtualAlloc\n",
                (long long)M, (long long)K, (long long)K, (long long)N,
                target.c_str(), edge.c_str());
        return 1;
    }
    std::vector<float> a_vec, b_vec, c_vec;
    std::vector<unsigned char> a_snap, b_snap;
    float *a_ptr = nullptr;
    float *b_ptr = nullptr;
    float *c_ptr = nullptr;
    auto snapshot = [](const void *p, size_t nbytes) {
        const unsigned char *b = static_cast<const unsigned char *>(p);
        return std::vector<unsigned char>(b, b + nbytes);
    };
    const size_t a_bytes = static_cast<size_t>(M * a_lb) * sizeof(float);
    const size_t b_bytes = static_cast<size_t>(K * b_lb) * sizeof(float);
    if (is_a) {
        a_ptr = reinterpret_cast<float *>(g.start);
        std::fill(a_ptr, a_ptr + layout_bytes / sizeof(float), 777.0f);
        std::vector<float> tmp(static_cast<size_t>(M * K));
        fill_random(tmp, 1.0f, 0x31323334u);
        for (int64_t i = 0; i < M; ++i)
            for (int64_t k = 0; k < K; ++k)
                a_ptr[i * a_lb + k] = tmp[static_cast<size_t>(i * K + k)];
        a_snap = snapshot(a_ptr, layout_bytes);
    } else {
        a_vec.resize(static_cast<size_t>(M * K));
        fill_random(a_vec, 1.0f, 0x31323334u);
        a_ptr = a_vec.data();
        a_snap = snapshot(a_ptr, a_bytes);
    }
    if (is_b) {
        b_ptr = reinterpret_cast<float *>(g.start);
        std::fill(b_ptr, b_ptr + layout_bytes / sizeof(float), 777.0f);
        std::vector<float> tmp(static_cast<size_t>(K * N));
        fill_random(tmp, 1.0f, 0x35363738u);
        for (int64_t k = 0; k < K; ++k)
            for (int64_t j = 0; j < N; ++j)
                b_ptr[k * b_lb + j] = tmp[static_cast<size_t>(k * N + j)];
        b_snap = snapshot(b_ptr, layout_bytes);
    } else {
        b_vec.resize(static_cast<size_t>(K * N));
        fill_random(b_vec, 1.0f, 0x35363738u);
        b_ptr = b_vec.data();
        b_snap = snapshot(b_ptr, b_bytes);
    }
    if (is_c) {
        c_ptr = reinterpret_cast<float *>(g.start);
        std::fill(c_ptr, c_ptr + layout_bytes / sizeof(float), -12345.0f);
    } else {
        c_vec.assign(static_cast<size_t>(M * N), -12345.0f);
        c_ptr = c_vec.data();
    }
    memory a_mem(a_md, eng, a_ptr);
    memory b_mem(b_md, eng, b_ptr);
    memory c_mem(c_md, eng, c_ptr);
    matmul::primitive_desc pd(eng, a_md, b_md, c_md);
    matmul prim(pd);
    std::unordered_map<int, memory> args;
    args[DNNL_ARG_SRC] = a_mem;
    args[DNNL_ARG_WEIGHTS] = b_mem;
    args[DNNL_ARG_DST] = c_mem;
    prim.execute(strm, args);
    strm.wait();
    const verify_result_t vr = verify_fp64(
            M, K, N, a_ptr, a_lb, b_ptr, b_lb, 0, c_ptr, c_lb);
    const bool prefix_ok = guard_prefix_ok(g);
    const bool tail_ok = guard_tail_ok(g);
    const bool a_ok = same_bytes(a_snap.data(), a_ptr, a_snap.size());
    const bool b_ok = same_bytes(b_snap.data(), b_ptr, b_snap.size());
    const bool inputs_unchanged = a_ok && b_ok;
    int64_t c_padding_modified = 0;
    if (is_c && c_lb > N) {
        for (int64_t i = 0; i < M; ++i)
            for (int64_t j = N; j < c_lb; ++j)
                if (c_ptr[i * c_lb + j] != -12345.0f) c_padding_modified++;
    }
    const bool ok_all = vr.ok && prefix_ok && tail_ok && inputs_unchanged;
    std::printf("M2GUARD shape=%lldx%lld:%lldx%lld target=%s edge=%s pad=%lld "
                "status=%s sampled=%lld max_abs_err=%.6g max_tol_ratio=%.6g "
                "prefix_canary_ok=%d trailing_canary_ok=%d canary_ok=%d "
                "inputs_unchanged=%d weights_unchanged=%d prefix_bytes=%lld "
                "tail_bytes=%lld layout_bytes=%lld pad_modified=%lld\n",
            (long long)M, (long long)K, (long long)K, (long long)N,
            target.c_str(), edge.c_str(), (long long)pad,
            ok_all ? "PASS" : "FAIL", (long long)vr.sampled, vr.max_abs,
            vr.max_tol_ratio, prefix_ok ? 1 : 0, tail_ok ? 1 : 0,
            (prefix_ok && tail_ok) ? 1 : 0, inputs_unchanged ? 1 : 0,
            b_ok ? 1 : 0, (long long)g.prefix, (long long)g.tail,
            (long long)layout_bytes, (long long)c_padding_modified);
    free_guard_buf(g);
    return ok_all ? 0 : 1;
}

int run_userscratch(engine &eng, stream &strm, int64_t M, int64_t K,
        int64_t N, const std::string &edge) {
    if (edge != "end" && edge != "start") {
        std::fprintf(stderr, "invalid scratchpad edge: %s\n", edge.c_str());
        return 2;
    }
    const memory::desc a_md(
            {M, K}, memory::data_type::f32, memory::format_tag::ab);
    const memory::desc b_md(
            {K, N}, memory::data_type::f32, memory::format_tag::ab);
    const memory::desc c_md(
            {M, N}, memory::data_type::f32, memory::format_tag::ab);
    primitive_attr attr;
    attr.set_scratchpad_mode(scratchpad_mode::user);
    matmul::primitive_desc pd(eng, a_md, b_md, c_md, attr);
    matmul prim(pd);
    const memory::desc sp_md = pd.scratchpad_desc();
    const size_t sp_bytes = sp_md.get_size();
    guard_buf_t g;
    if (!alloc_guard_buf(g, sp_bytes, edge == "start")) {
        std::printf("M3SCRATCH shape=%lldx%lld:%lldx%lld status=FAIL "
                    "msg=VirtualAlloc_or_empty_scratchpad\n",
                (long long)M, (long long)K, (long long)K, (long long)N);
        return 1;
    }
    std::vector<float> a_data(static_cast<size_t>(M * K));
    std::vector<float> b_data(static_cast<size_t>(K * N));
    std::vector<float> c_data(static_cast<size_t>(M * N), -12345.0f);
    fill_random(a_data, 1.0f, 0x41424344u);
    fill_random(b_data, 1.0f, 0x45464748u);
    const auto a_snap = a_data;
    const auto b_snap = b_data;
    memory a_mem(a_md, eng, a_data.data());
    memory b_mem(b_md, eng, b_data.data());
    memory c_mem(c_md, eng, c_data.data());
    memory sp_mem(sp_md, eng, g.start);
    std::unordered_map<int, memory> args;
    args[DNNL_ARG_SRC] = a_mem;
    args[DNNL_ARG_WEIGHTS] = b_mem;
    args[DNNL_ARG_DST] = c_mem;
    args[DNNL_ARG_SCRATCHPAD] = sp_mem;
    prim.execute(strm, args);
    strm.wait();
    const verify_result_t vr
            = verify_fp64(M, K, N, a_data.data(), K, b_data.data(), N, 0,
                    c_data.data(), N);
    const bool prefix_ok = guard_prefix_ok(g);
    const bool tail_ok = guard_tail_ok(g);
    const bool inputs_unchanged
            = same_bytes(a_snap.data(), a_data.data(),
                      a_data.size() * sizeof(float))
            && same_bytes(b_snap.data(), b_data.data(),
                    b_data.size() * sizeof(float));
    const bool ok = vr.ok && prefix_ok && tail_ok && inputs_unchanged;
    std::printf("M3SCRATCH shape=%lldx%lld:%lldx%lld edge=%s status=%s "
                "scratchpad_bytes=%lld start_mod64=%llu sampled=%lld "
                "max_abs_err=%.6g max_tol_ratio=%.6g prefix_canary_ok=%d "
                "trailing_canary_ok=%d canary_ok=%d inputs_unchanged=%d "
                "prefix_bytes=%lld tail_bytes=%lld\n",
            (long long)M, (long long)K, (long long)K, (long long)N,
            edge.c_str(), ok ? "PASS" : "FAIL", (long long)sp_bytes,
            (unsigned long long)((uintptr_t)g.start) % 64,
            (long long)vr.sampled, vr.max_abs, vr.max_tol_ratio,
            prefix_ok ? 1 : 0, tail_ok ? 1 : 0, (prefix_ok && tail_ok) ? 1 : 0,
            inputs_unchanged ? 1 : 0, (long long)g.prefix,
            (long long)g.tail);
    free_guard_buf(g);
    return ok ? 0 : 1;
}
#endif

struct conc_result_t {
    int rc = 1;
    int cycles_ok = 0;
    double max_tol_ratio = 0.0;
    int64_t M = 0, K = 0, N = 0;
    bool scratch_canary_ok = true;
    std::string err;
};

int run_conc_independent(int64_t M, int64_t K, int64_t N, int workers,
        int cycles) {
    if (workers < 1 || cycles < 1) return 2;
    std::vector<conc_result_t> results(workers);
    barrier_t bar(workers);
    std::vector<std::thread> ths;
    ths.reserve(workers);
    for (int w = 0; w < workers; ++w) {
        ths.emplace_back([&, w] {
            conc_result_t &r = results[w];
            try {
                if (!bar.arrive_and_wait(30000)) {
                    r.err = "barrier_timeout";
                    return;
                }
                int64_t Mw = M, Kw = K, Nw = N;
                if (w % 4 == 1) {
                    Mw = std::min<int64_t>(256, M + 31);
                    Nw = N + 8;
                } else if (w % 4 == 2) {
                    Mw = std::min<int64_t>(256, M + 64);
                    Kw = K + 1;
                } else if (w % 4 == 3) {
                    Nw = N + 16;
                }
                r.M = Mw;
                r.K = Kw;
                r.N = Nw;
                engine weng(engine::kind::cpu, 0);
                stream wstrm(weng);
                bool ok = true;
                double max_tol = 0.0;
                for (int cyc = 0; cyc < cycles && ok; ++cyc) {
                    const uint32_t seed_a
                            = 0x51000000u + uint32_t(w * 131 + cyc * 17);
                    const uint32_t seed_b = seed_a ^ 0x00ff00ffu;
                    std::vector<float> a(static_cast<size_t>(Mw * Kw));
                    std::vector<float> b(static_cast<size_t>(Kw * Nw));
                    std::vector<float> c(
                            static_cast<size_t>(Mw * Nw), -12345.0f);
                    fill_random(a, 1.0f, seed_a);
                    fill_random(b, 1.0f, seed_b);
                    const auto a_snap = a;
                    const auto b_snap = b;
                    const memory::desc amd = make_md2(Mw, Kw, Kw);
                    const memory::desc bmd = make_md2(Kw, Nw, Nw);
                    const memory::desc cmd = make_md2(Mw, Nw, Nw);
                    memory amem(amd, weng, a.data());
                    memory bmem(bmd, weng, b.data());
                    memory cmem(cmd, weng, c.data());
                    std::unordered_map<int, memory> args;
                    args[DNNL_ARG_SRC] = amem;
                    args[DNNL_ARG_WEIGHTS] = bmem;
                    args[DNNL_ARG_DST] = cmem;
                    {
                        matmul::primitive_desc pd(weng, amd, bmd, cmd);
                        matmul prim(pd);
                        prim.execute(wstrm, args);
                        wstrm.wait();
                        const verify_result_t vr = verify_fp64(Mw, Kw, Nw,
                                a.data(), Kw, b.data(), Nw, 0, c.data(), Nw);
                        max_tol = std::max(max_tol, vr.max_tol_ratio);
                        if (!vr.ok) ok = false;
                        if (!same_bytes(a_snap.data(), a.data(),
                                    a.size() * sizeof(float))
                                || !same_bytes(b_snap.data(), b.data(),
                                        b.size() * sizeof(float)))
                            ok = false;
                        // Second execution with changed weights on the same
                        // primitive within this thread.
                        fill_random(b, 0.75f, seed_b ^ 0x13572468u);
                        const auto b_snap2 = b;
                        std::fill(c.begin(), c.end(), -12345.0f);
                        prim.execute(wstrm, args);
                        wstrm.wait();
                        const verify_result_t vr2 = verify_fp64(Mw, Kw, Nw,
                                a.data(), Kw, b.data(), Nw, 0, c.data(), Nw);
                        max_tol = std::max(max_tol, vr2.max_tol_ratio);
                        if (!vr2.ok) ok = false;
                        if (!same_bytes(b_snap2.data(), b.data(),
                                    b.size() * sizeof(float)))
                            ok = false;
                    }
                    if (ok) r.cycles_ok++;
                }
                r.max_tol_ratio = max_tol;
                r.rc = ok ? 0 : 1;
            } catch (const std::exception &e) {
                r.err = e.what();
                r.rc = 1;
            } catch (...) {
                r.err = "unknown_exception";
                r.rc = 1;
            }
        });
    }
    const bool released = bar.release(30000);
    for (auto &t : ths)
        t.join();
    bool all_ok = released;
    for (int w = 0; w < workers; ++w) {
        if (results[w].rc != 0) all_ok = false;
        std::printf("M3CONC scenario=independent worker=%d shape=%lldx%lld:%lldx%lld "
                    "status=%s cycles_ok=%d/%d max_tol_ratio=%.6g err=%s\n",
                w, (long long)results[w].M, (long long)results[w].K,
                (long long)results[w].K, (long long)results[w].N,
                results[w].rc == 0 ? "PASS" : "FAIL", results[w].cycles_ok,
                cycles, results[w].max_tol_ratio, results[w].err.c_str());
    }
    std::printf("M3CONC_SUMMARY scenario=independent workers=%d cycles=%d "
                "status=%s\n",
            workers, cycles, all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}

int run_conc_shared_user(int64_t M, int64_t K, int64_t N, int workers,
        int cycles) {
    if (workers < 1 || cycles < 1) return 2;
    engine eng(engine::kind::cpu, 0);
    const memory::desc amd = make_md2(M, K, K);
    const memory::desc bmd = make_md2(K, N, N);
    const memory::desc cmd = make_md2(M, N, N);
    primitive_attr attr;
    attr.set_scratchpad_mode(scratchpad_mode::user);
    matmul::primitive_desc pd(eng, amd, bmd, cmd, attr);
    matmul prim(pd);
    const memory::desc sp_md = pd.scratchpad_desc();
    const size_t sp_bytes = sp_md.get_size();
    std::printf("M3CONC_SHARED_START shape=%lldx%lld:%lldx%lld "
                "scratchpad_bytes=%lld workers=%d cycles=%d\n",
            (long long)M, (long long)K, (long long)K, (long long)N,
            (long long)sp_bytes, workers, cycles);
    if (sp_bytes == 0) return 1;
    std::vector<stream> streams;
    streams.reserve(workers);
    for (int w = 0; w < workers; ++w)
        streams.emplace_back(eng);
    std::vector<conc_result_t> results(workers);
    barrier_t bar(workers);
    std::vector<std::thread> ths;
    ths.reserve(workers);
    for (int w = 0; w < workers; ++w) {
        ths.emplace_back([&, w] {
            conc_result_t &r = results[w];
            r.M = M;
            r.K = K;
            r.N = N;
            try {
                if (!bar.arrive_and_wait(30000)) {
                    r.err = "barrier_timeout";
                    return;
                }
                const size_t raw_size = sp_bytes + 256;
                std::vector<unsigned char> raw(raw_size, 0);
                uintptr_t base_addr
                        = reinterpret_cast<uintptr_t>(raw.data());
                uintptr_t aligned = (base_addr + 64 + 63) & ~uintptr_t(63);
                unsigned char *sp_start
                        = reinterpret_cast<unsigned char *>(aligned);
                unsigned char *pre_canary = sp_start - 64;
                unsigned char *post_canary = sp_start + sp_bytes;
                bool ok = true;
                double max_tol = 0.0;
                for (int cyc = 0; cyc < cycles && ok; ++cyc) {
                    std::fill(pre_canary, pre_canary + 64, 0x5A);
                    std::fill(post_canary, post_canary + 64, 0xA5);
                    const uint32_t seed_a
                            = 0x61000000u + uint32_t(w * 271 + cyc * 19);
                    const uint32_t seed_b = seed_a ^ 0x00330033u;
                    std::vector<float> a(static_cast<size_t>(M * K));
                    std::vector<float> b(static_cast<size_t>(K * N));
                    std::vector<float> c(
                            static_cast<size_t>(M * N), -12345.0f);
                    fill_random(a, 1.0f, seed_a);
                    fill_random(b, 1.0f, seed_b);
                    const auto a_snap = a;
                    const auto b_snap = b;
                    memory amem(amd, eng, a.data());
                    memory bmem(bmd, eng, b.data());
                    memory cmem(cmd, eng, c.data());
                    {
                        memory sp_mem(sp_md, eng, sp_start);
                        std::unordered_map<int, memory> args;
                        args[DNNL_ARG_SRC] = amem;
                        args[DNNL_ARG_WEIGHTS] = bmem;
                        args[DNNL_ARG_DST] = cmem;
                        args[DNNL_ARG_SCRATCHPAD] = sp_mem;
                        prim.execute(streams[w], args);
                        streams[w].wait();
                    }
                    const verify_result_t vr = verify_fp64(M, K, N,
                            a.data(), K, b.data(), N, 0, c.data(), N);
                    max_tol = std::max(max_tol, vr.max_tol_ratio);
                    if (!vr.ok) ok = false;
                    if (!same_bytes(a_snap.data(), a.data(),
                                a.size() * sizeof(float))
                            || !same_bytes(b_snap.data(), b.data(),
                                    b.size() * sizeof(float)))
                        ok = false;
                    for (int i = 0; i < 64; ++i)
                        if (pre_canary[i] != 0x5A
                                || post_canary[i] != 0xA5) {
                            ok = false;
                            r.scratch_canary_ok = false;
                            break;
                        }
                    if (ok) r.cycles_ok++;
                }
                r.max_tol_ratio = max_tol;
                r.rc = ok ? 0 : 1;
            } catch (const std::exception &e) {
                r.err = e.what();
                r.rc = 1;
            } catch (...) {
                r.err = "unknown_exception";
                r.rc = 1;
            }
        });
    }
    const bool released = bar.release(30000);
    for (auto &t : ths)
        t.join();
    bool all_ok = released;
    for (int w = 0; w < workers; ++w) {
        if (results[w].rc != 0) all_ok = false;
        std::printf("M3CONC scenario=shared_user worker=%d "
                    "shape=%lldx%lld:%lldx%lld status=%s cycles_ok=%d/%d "
                    "max_tol_ratio=%.6g scratch_canary_ok=%d err=%s\n",
                w, (long long)results[w].M, (long long)results[w].K,
                (long long)results[w].K, (long long)results[w].N,
                results[w].rc == 0 ? "PASS" : "FAIL", results[w].cycles_ok,
                cycles, results[w].max_tol_ratio,
                results[w].scratch_canary_ok ? 1 : 0,
                results[w].err.c_str());
    }
    std::printf("M3CONC_SUMMARY scenario=shared_user workers=%d cycles=%d "
                "status=%s\n",
            workers, cycles, all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}

void usage() {
    std::fprintf(stderr,
            "usage:\n"
            "  m2_probe reference M K N [mode:0=random+repeat+change,1=zeros,"
            "2=small,3=large,4=identity,5=all_pos,6=all_neg,7=mixed,"
            "8=cancel,9=subnormal_in,10=subnormal_out,11=nonfinite]\n"
            "  m2_probe guard M K N [A|B|C] [end|start] [pad]\n"
            "  m2_probe userscratch M K N [end|start]\n"
            "  m2_probe strided M K N [pad]\n"
            "  m2_probe unaligned M K N [offset_elems]\n"
            "  m2_probe offset M K N\n"
            "  m2_probe config M K N\n"
            "  m2_probe pd_threads M K N T1,T2,...\n"
            "  m2_probe concurrent M K N [independent|shared_user] "
            "[workers] [cycles]\n");
}

std::vector<int> parse_thread_list(const char *s) {
    std::vector<int> out;
    if (!s) return out;
    const char *p = s;
    while (*p) {
        char *end = nullptr;
        long v = std::strtol(p, &end, 10);
        if (end == p) break;
        if (v > 0) out.push_back(int(v));
        p = end;
        if (*p == ',') ++p;
    }
    return out;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 5) {
        usage();
        return 2;
    }
    const std::string mode = argv[1];
    const int64_t M = std::strtoll(argv[2], nullptr, 10);
    const int64_t K = std::strtoll(argv[3], nullptr, 10);
    const int64_t N = std::strtoll(argv[4], nullptr, 10);
    if (M <= 0 || K <= 0 || N <= 0) {
        usage();
        return 2;
    }
    try {
        if (mode == "concurrent") {
            const std::string scenario = argc >= 6 ? argv[5] : "independent";
            const int workers = argc >= 7 ? std::atoi(argv[6]) : 4;
            const int cycles = argc >= 8 ? std::atoi(argv[7]) : 3;
            if (scenario == "independent")
                return run_conc_independent(M, K, N, workers, cycles);
            if (scenario == "shared_user")
                return run_conc_shared_user(M, K, N, workers, cycles);
            usage();
            return 2;
        }
        engine eng(engine::kind::cpu, 0);
        stream strm(eng);
        if (mode == "reference") {
            const int ref_mode = argc >= 6 ? std::atoi(argv[5]) : 0;
            return run_reference(eng, strm, M, K, N, ref_mode);
        }
        if (mode == "guard") {
#ifdef _WIN32
            const std::string target = argc >= 6 ? argv[5] : "B";
            const std::string edge = argc >= 7 ? argv[6] : "end";
            const int64_t pad
                    = argc >= 8 ? std::strtoll(argv[7], nullptr, 10) : 0;
            return run_guard(eng, strm, M, K, N, target, edge, pad);
#else
            std::fprintf(stderr, "guard mode requires Windows\n");
            return 2;
#endif
        }
        if (mode == "userscratch") {
#ifdef _WIN32
            const std::string edge = argc >= 6 ? argv[5] : "end";
            return run_userscratch(eng, strm, M, K, N, edge);
#else
            std::fprintf(stderr, "userscratch guard mode requires Windows\n");
            return 2;
#endif
        }
        if (mode == "strided") {
            const int64_t pad = argc >= 6 ? std::strtoll(argv[5], nullptr, 10)
                                         : 32;
            return run_strided(eng, strm, M, K, N, pad);
        }
        if (mode == "unaligned") {
            const int64_t off
                    = argc >= 6 ? std::strtoll(argv[5], nullptr, 10) : 1;
            return run_unaligned(eng, strm, M, K, N, off);
        }
        if (mode == "offset") {
            return run_offset(eng, strm, M, K, N);
        }
        if (mode == "config") {
            return run_config(eng, M, K, N);
        }
        if (mode == "pd_threads") {
            if (argc < 6) {
                usage();
                return 2;
            }
            const std::vector<int> threads = parse_thread_list(argv[5]);
            if (threads.empty()) return 2;
            return run_pd_threads(eng, strm, M, K, N, threads);
        }
    } catch (const dnnl::error &e) {
        std::printf("M2PROBE mode=%s shape=%lldx%lld:%lldx%lld status=ERROR "
                    "code=%d msg=%s\n",
                mode.c_str(), (long long)M, (long long)K, (long long)K,
                (long long)N, (int)e.status, e.what());
        return 1;
    } catch (const std::exception &e) {
        std::printf("M2PROBE mode=%s shape=%lldx%lld:%lldx%lld status=ERROR "
                    "msg=%s\n",
                mode.c_str(), (long long)M, (long long)K, (long long)K,
                (long long)N, e.what());
        return 1;
    }
    usage();
    return 2;
}
