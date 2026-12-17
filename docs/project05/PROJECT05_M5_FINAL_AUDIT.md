# PROJECT05_M5_FINAL_AUDIT.md

## M5 Final Source Audit & Engineering Acceptance — oneDNN CPU Performance Engineering (老五)

**Stage:** M5 Final Source Audit & Engineering Acceptance  
**Project:** oneDNN-CPU-Performance-Engineering (internal codename 老五, PROJECT 05)  
**Baseline:** oneDNN upstream tag `v3.14.2`, commit `4db284662a37cf46401655b5ee99391d9de52c00`  
**Branch:** `project05/main`  
**HEAD (M4 final record):** `202991c6189ac4ed6582b952b19ca31c32b208e6`  
**M5 fix commit:** to be created locally (no push/tag)  
**Generated:** 2026-12-17T13:20:00Z  
**Auditor:** Kilo (independent source code auditor)

---

## Executive Summary

M5 completed successfully. Overall verdict: **PASS — ready for M6 push/tag decision (requires explicit authorization).**

- **100% of autonomous core source reviewed.** The only oneDNN core change is the insertion-only `src/cpu/x64/matmul/brgemm_matmul_utils.cpp` (+166/-0 vs baseline) implementing the M2/M4 Candidate B cost-aware B-copy gate.
- **No P0/P1 defects.** One P3 robustness fix (M5-01: cache-unknown conservative fallback) applied and verified.
- **Correctness:** test_matmul 47/47 PASS, test_gemm_f32 117/117 PASS, benchdnn smoke 2/2 PASS (domain + non-domain).
- **Performance (Phase F recomputation from raw CSVs):** P8 median 1.1305x, ALL24 median 1.1165x; ENABLE thresholds met (P8 52/52 ≥1.058x, ALL24 49/49 ≥1.094x); all sub-0.95 rows are out-of-domain small shapes.
- **No upstream test weakening, no adverse-sample hiding, no API/ABI/JIT/Xbyak/other-ISA changes.**
- **M6 delivery (push/tag) explicitly deferred** awaiting authorization.

---

## Phase A — Source Scope & Diff Inventory

**Comparison:** `git diff 4db284662a37cf46401655b5ee99391d9de52c00..HEAD`

| Metric | Value |
|--------|-------|
| Files changed (total) | 2,604 |
| Insertions (total) | 72,467 |
| Deletions (total) | 0 |
| oneDNN core source files changed | 1 (`src/cpu/x64/matmul/brgemm_matmul_utils.cpp`) |
| oneDNN core source insertions | 166 |
| oneDNN core source deletions | 0 |

All remaining changed files are autonomous project05 docs/scripts/tools/evidence. No upstream `CMakeLists.txt`, API/ABI, JIT, Xbyak, or other-ISA source was modified. Deletion count is 0 — nothing was removed from upstream.

---

## Phase B — Core Source Review: `brgemm_matmul_utils.cpp`

### B1 — Modified Functions & Insertions

| Function | Type | Description |
|----------|------|-------------|
| `is_avx2_f32_plain_b_copy_domain(...)` | NEW | Domain predicate: AVX2, f32, plain layouts, 2D, batch=1, static dims, zero offset, no bias/reduce/sum/eltwise/binary/scales/decompression/sparse/zp, M∈[2,256], N≥2304 mult-of-8 non-pow2, K≥2048. |
| `avx2_f32_plain_b_copy_cost_t` | NEW struct | Cost model: span_bytes, l3_bytes, q=FLOPs/copy_bytes, nthr, profitable flag. |
| `evaluate_avx2_f32_plain_b_copy_cost(...)` | NEW | Computes span vs L3 estimate, q threshold (>=8, doubled to >=16 when nthr > get_num_cores()), sets profitable. |
| `should_enable_avx2_f32_plain_b_copy(...)` | NEW | Domain AND cost gate; returns bool for `use_buffer_b` flip. |
| `init_brgemm_matmul_conf(...)` | EDIT | Added gating block + verbose diagnostics after `compute_blocking_heuristic`, before LDB/set_B_flags/init_aux_values/init_scratchpad. |

### B2 — Includes Added

- `<thread>` (for `std::thread::hardware_concurrency()`)
- `"common/verbose.hpp"` (for opt-in verbose diagnostics)

### B3 — Initialization Order Verified (Phase C)

The `use_buffer_b` flip occurs **after** `compute_blocking_heuristic` and **before** LDB (`get_actual_LDB()`), `set_B_flags`, `init_aux_values`, and `init_scratchpad`. `use_buffer_b` is only flipped `false -> true`, never `true -> false`. The declined path leaves the descriptor/buffer/kernel config identical to upstream U.

### B4 — Call Chain

`dnnl_matmul_primitive_desc_create` → `matmul_desc_init` → engine implementation list → `cpu_matmul_list:get_matmul_impl_list` → `brgemm_matmul_t<avx2>` → `init_brgemm_matmul_conf` → **(NEW)** `should_enable_avx2_f32_plain_b_copy` → `bgmmc.use_buffer_b=true` → LDB → `init_aux_values` → `init_scratchpad` (buffer_b) → JIT copy kernel → `execute_body` → `parallel()`.

---

## Phase C — Cost Predicate & Threshold Review

- Cache-residency: `span_bytes <= l3_est` where `l3_est = get_per_core_cache_size(3) * std::thread::hardware_concurrency()`.
- Compute intensity: `q = FLOPs / copy_bytes >= 8`; doubled to `>= 16` when `nthr > get_num_cores()` (oversubscription).
- Declined → upstream direct plain-B path preserved (`use_buffer_b=false`).
- M5 fix: cache/topology unavailable (`per_core_l3==0 || total_threads==0`) → `profitable=false` (was `true` default).

**Documented limitations (not defects):**
- `get_num_cores()=12` is an imperfect physical-core proxy on this hybrid CPU (8 P + 8 E).
- `l3_bytes` uses `hardware_concurrency()` (24 logical) not the process affinity mask; overestimates per-process cache under P8/P16 pinning.

---

## Phase D — Platform Cache API Contract

Read `src/cpu/platform.cpp`: `get_per_core_cache_size(1/2/3)` and `get_num_cores()`. Host probe values: L1=32768, L2=1048576, L3=1310720 bytes/core; `get_num_cores()=12`; `hardware_concurrency()=24`. L3 estimate = 1,310,720 × 24 = 31,457,280 bytes. Contract consistent with cost model usage.

---

## Phase E — Test/Script/Tool Review

All autonomous tools/scripts/docs listed in `SOURCE_AUDIT_LEDGER.json` reviewed. Status: all REVIEWED. The cross-platform POSIX template `scripts/project05/run_m4_cross_platform_template.sh` is unexecuted (no Linux/WSL distro) and documented as out-of-scope for M5.

---

## Phase F — Performance Recomputation (Independently Recomputed from Raw CSVs)

**Input files:** `docs/project05/evidence/m4/perf/summary_m4_final_B_P8.txt` and `summary_m4_final_B_ALL24.txt` (92 shapes each, frozen M4 final regression matrix).

| Metric | P8 | ALL24 |
|--------|----|-------|
| Shapes | 92 | 92 |
| Median speedup | 1.1305x | 1.1165x |
| Min speedup | 0.900x | 0.909x |
| Max speedup | 4.669x | 3.291x |
| ENABLE rows ≥ threshold | 52/52 (≥1.058) | 49/49 (≥1.094) |
| Below 1.0x | 20 | 19 |
| Regressions < 0.95x | 3 | 2 |

**All regressions are out-of-domain small shapes** (N < 2304, tiny M/K, odd M) where copy overhead exceeds compute amortization. Expected and documented; no in-domain regression below 0.95x.

Threshold claims verified: P8 ENABLE 52/52 ≥1.058x, ALL24 ENABLE 49/49 ≥1.094x. Holdout independence confirmed (freeze 2026-12-17T11:59:17Z, Holdout not used for threshold selection). Noise floor: 5-pair/U-U medians 0.972–1.026; single-shape 9-pair rechecks retained.

---

## Phase G — Negative-Sample Closeout

Historical negative samples closed by Candidate B fallback (restores upstream config via generic cost condition, no shape blacklist):

| Sample | Before (A) | After (B) |
|--------|-----------|-----------|
| 2x2048x2304 ALL24 | 0.524x | ~1.0x |
| 2x2048x2304 P8 | 0.821x | ~1.0x |
| G1 16x2056x2312 E8 | 0.849x | 0.969x |
| G1 MIX16 16x2056x2312 | 0.839x | 1.024x |
| G1 ALL24 16x2056x2312 | 0.953x | 1.019x |
| G4 6x3072x2368 ALL24 | 0.878x | 1.002x |
| 20x2056x2368 ALL24 | 0.950x | ~0.97–1.04 (noise) |

Trade-offs accepted and documented (A wins sacrificed intentionally after Holdout freeze): 6x3072x2368 P8 1.173x, 16x2056x2312 P8 1.097x/P16 1.492x/T2 1.182x, 20x2056x2304 ALL24 1.141x, holdout 12x2304x2560 P8 1.621x, 96x2304x2528 ALL24 1.148x.

---

## Phase H — Cross-Platform Review

Not executed (no Linux/WSL distro, no GCC/Clang/UBSan/TSan/TBB, Windows/MSVC only). Cross-platform POSIX template `scripts/project05/run_m4_cross_platform_template.sh` remains unexecuted and documented as out-of-scope for M5. Single-host AVX2 performance claim only; no cross-hardware claim.

---

## Phase I — Defect Register

| ID | Severity | Description | Status |
|----|----------|-------------|--------|
| M5-01 | P3 | `evaluate_avx2_f32_plain_b_copy_cost` defaulted to `profitable=true` when cache/topology info unavailable. | FIXED |

**Fix:** When `per_core_l3==0 || total_threads==0`, set `profitable=false` and return early, preserving the upstream direct plain-B path. Comment updated.

**Verification:** Rebuilt `win-release` dnnl.dll; test_matmul 47/47 PASS, test_gemm_f32 117/117 PASS, benchdnn smoke 2/2 PASS. Performance impact: none on this host (cache info always available).

**Open items (documented limitations, not defects):**
- `get_num_cores()=12` imperfect physical-core proxy on hybrid CPU.
- `l3_bytes` uses `hardware_concurrency()` (24 logical) not process affinity mask.
- Single-host (i7-14650HX); no PMU/perf counters; no cross-hardware AVX2 performance claim.

---

## Phase J — Acceptance Testing

| Test | Passed | Failed | Exit Code | Log |
|------|--------|--------|-----------|-----|
| test_matmul (Release) | 47 | 0 | 0 | `docs/project05/evidence/m5/test_matmul_release.log` |
| test_gemm_f32 (Release) | 117 | 0 | 0 | `docs/project05/evidence/m5/test_gemm_f32_release.log` |
| benchdnn smoke (Release) | 2 | 0 | 0 | `docs/project05/evidence/m5/benchdnn_smoke_release.log` |

Benchdnn smoke shapes: `32x2048:2048x2304` (domain) + `512x2048:2048x2304` (non-domain control).

M5 fix verification: cache-unknown fallback hardened (`profitable=false`); rebuild + all acceptance tests PASS.

---

## Phase K — Report & Evidence Governance

### Deliverables written

| File | Status |
|------|--------|
| `docs/project05/audit/SOURCE_AUDIT_LEDGER.json` | Written, valid JSON |
| `docs/project05/audit/REQUIREMENTS_TRACEABILITY.json` | Written, valid JSON (typo fixed: `限ATION`→`限制`) |
| `docs/project05/audit/FINAL_ACCEPTANCE_SUMMARY.json` | Written, valid JSON |
| `docs/project05/PROJECT05_M5_FINAL_AUDIT.md` | This report |
| `PROJECT_STATE.md` | Updated to M5 complete |

### Evidence preserved

- No history overwritten, no force-push, no rewrite.
- All M0-M4 raw logs/CSVs retained in `docs/project05/evidence/m{0,1,2,3,4}/`.
- M5 acceptance logs in `docs/project05/evidence/m5/`.
- Bulk evidence cataloged per-stage in `evidence/README` files (not re-listed one-by-one due to volume).

---

## M6 Readiness

| Item | Status | Authorization Required |
|------|--------|----------------------|
| Local M5 commit (audit + P3 fix) | To be created | No (user-local) |
| Push to origin | Not performed | Yes (explicit M6) |
| Create Release tag | Not performed | Yes (explicit M6) |
| Cross-platform verification | Deferred | N/A (no Linux/WSL distro) |

**Scope limits respected:** No new optimization direction, no adaptive thread scheduling, no blocking-heuristic/BRGEMM/Xbyak rewrite, no AVX-512/BF16/INT8/GPU work, no API/ABI change, no autotuning, no benchmark hardcoding, no deleting adverse samples, no fabricated hardware counters.

---

## Conclusion

M5 Final Source Audit & Engineering Acceptance: **PASS.** The autonomous change is minimal, insertion-only, well-gated, correctly ordered at init, and verified by correctness + acceptance tests. Performance recomputed independently from raw data confirms the M4 claims with all regressions confined to out-of-domain small shapes. One P3 robustness fix applied and verified. Ready for M6 push/tag decision pending explicit authorization.
