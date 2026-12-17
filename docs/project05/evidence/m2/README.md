# evidence/m2 — index (PROJECT 05 M2)

Local Windows 11 / MSVC 19.44 / Release (and Debug/ASan where noted) / f32 `ab/ab/ab` unless noted.
Baseline = preserved clean v3.14.2 `build/baseline-v3.14.2/benchdnn.exe` + `dnnl.dll`; candidate = formal Release `build/win-release`.
P8 = `OMP_NUM_THREADS=8`, affinity mask `0x5555`.
No hardware PMU available; M1DIAG copy/BRGEMM counts are software kernel counts, not DRAM/cache traffic.

## Formal source / mechanism

- `../../PROJECT05_M2_IMPLEMENTATION.md` — unified M2 report (A–S).
- `diag_formal_vs_baseline.txt` — fresh formal-predicate diagnostic build vs baseline diagnostic DLL: config, LDB, scratchpad, copy calls/bytes, BRGEMM calls, fallback/pow2/tail cases.
- `config_validation_all.txt` — actual config/hit lines for validation shapes at P8 vs ALL24.
- `summary_mchunks_proto.txt` + `perf_mchunks_proto.csv` — M1-prototype policy on M_chunks>1 shapes (justifies no M_chunks==1 restriction).
- `build_diag_formal.log`, `build_asan.log`, `build_asan_resume.log`, `configure_asan.log` — diagnostic/ASan build logs.

## Correctness / boundary / memory safety

- `regression_m2_reg*.csv` + `reg_*.log` + `run_regression_*.log` — 36-case regression matrix across P8/1t/T2/T4/ALL24/default (216 runs, all pass expected hit/fallback).
- `summary_m2_probe.txt` + `probe_m2_probe_*.log` — independent FP64 reference probe (targets/boundaries/zeros/small/large/changing weights), guard-page tests (6 shapes), padded A/B/C strides, submemory offset baseline/candidate (pre-existing upstream limitation).
- `probe_threads_m2.log` — FP64/guard probes across 1t/T2/T4/P8/ALL24/default.
- `benchdnn_smoke_m2.log`, `benchdnn_shapes_2d_m2.log`, `benchdnn_bitwise_m2.log`, `benchdnn_debug_sample_m2.log`, `benchdnn_asan_sample_m2.log`.
- `gtest_api_c_release.log`, `gtest_api_c_debug.log`, `ctest_basic_release_m2.log`, `gtest_test_matmul_release_m2.log`, `gtest_test_matmul_debug_m2.log`, `gtest_test_gemm_f32_release_m2.log`, `gtest_test_gemm_f32_debug_m2.log`.

## Formal performance (paired interleaved baseline vs candidate)

- Target P8 5 pairs: `summary_m2_target_P8.txt`, `perf_m2_target_P8.csv`, raw `perf_m2_target_P8_*_pair*.log`.
- Target ALL24 5 pairs: `summary_m2_target_ALL24.txt`, `perf_m2_target_ALL24.csv`, raw logs.
- Independent validation P8/ALL24 5 pairs, 1t 3 pairs: `summary_m2_valid_P8.txt`, `summary_m2_valid_ALL24.txt`, `summary_m2_valid_1t.txt`, CSVs/raw logs.
- Non-target P8 3 pairs: `summary_m2_nontarget_P8.txt`; recheck 7 pairs: `summary_m2_recheck_P8.txt` (confirms initial 3-pair apparent regressions were noise).
- Non-target layout/dtype/GEMV 7 pairs: `summary_paths_m2.txt`, `perf_paths_m2.csv`, raw `perf_paths_*.log`.
- Superseded/noisy: 3-pair non-target initial values are in `summary_m2_nontarget_P8.txt`; use `summary_m2_recheck_P8.txt` for the rechecked controls. `perf_paths_m2.csv` currently holds the final 7-pair run. `perf_mchunks_proto.*` is M1 prototype diagnostic (not formal candidate) used only for M_chunks>1 decision evidence; raw official candidate numbers are target/valid/nontarget/paths above.
