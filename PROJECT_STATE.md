# PROJECT_STATE.md

## Current stage

- Stage: **M6 complete — PROJECT 05 final delivery sealed**.
- Release verdict: **FINAL RELEASE PASS — PROJECT 05 SEALED**.
- Final business source commit: `fd6b6179b3ee2210dae53923f2f4c73b37d9fd5b` (M5 final local commit; contains M5-01 cache-unknown fallback). Core file `src/cpu/x64/matmul/brgemm_matmul_utils.cpp` blob `d65474fdb399c11b5ba15a4f545b301ddf11dc70`, +172/-0 vs fixed upstream; no core source change in M6.
- Final release tag: `project05-v1.0.0` (annotated, on final seal commit; see Q/final delivery output).
- M6 delivery content commit: `b0bf5ace454db9bb1fbd3a7e4ab83f98e17e9341` (`docs: finalize Project 05 delivery and validation evidence`); pushed to personal `origin`, remote branch SHA verified equal (`git ls-remote origin refs/heads/project05/main`); default branch `project05/main` verified via `git ls-remote --symref origin HEAD`.
- Final seal commit: tag `project05-v1.0.0` target (records content commit SHA and remote verification; pushed together with tag to `origin`, remote verified after push).
- Formal docs: `docs/project05/DELIVERY_REPORT.md` (unified A–Q report), `docs/project05/README.md` (Chinese project entry), `docs/project05/PERFORMANCE.md` section 15 (statistical reconciliation), `docs/project05/audit/SOURCE_AUDIT_LEDGER.json`, `REQUIREMENTS_TRACEABILITY.json`, `FINAL_ACCEPTANCE_SUMMARY.json`, `docs/project05/evidence/m6/` (logs, retest, demo, test matrix).
- Historical M0–M5 reports preserved as process evidence; M6 reconciliation corrects M5's outdated +166/-0 statement (true final +172/-0), ALL24 ENABLE 49/49 miscount (true 47/47), and missing M5 smoke log reference (final-source smoke log in `evidence/m6/benchdnn_smoke_release.log`).

## Final source and mechanism (authoritative)

- Upstream baseline: tag `v3.14.2`, commit `4db284662a37cf46401655b5ee99391d9de52c00`; full upstream history/LICENSE/NOTICE preserved.
- Mechanism: within verified AVX2 FP32 Plain-Weight MatMul applicability domain, actively enable the existing B-copy/B-buffer compute path only when the cost gate passes: if plain-B span fits estimated L3 (`get_per_core_cache_size(3)*hardware_concurrency()`), require `q = FLOPs/copy_bytes >= 8`, doubled to `>= 16` when `nthr > get_num_cores()`; worksets exceeding L3 estimate are copy-favorable. If declined or cache/topology unavailable (`per_core_l3==0 || total_threads==0`), `profitable=false` and the upstream direct plain-B path is preserved (`use_buffer_b=false`, LDB/blocking/scratchpad identical to upstream). No new microkernel/JIT/Xbyak/blocking rewrite; no API/ABI change.
- Init order: `use_buffer_b` flipped false->true after `compute_blocking_heuristic`, before `wei_n_blk`/`LDB`/`set_B_flags`/`init_aux_values`/`init_scratchpad`/copy kernel creation.

## Final performance statistics (authoritative, unified)

- Environment: i7-14650HX (8 P-core SMT + 8 E-core, 24 logical CPU, 30 MB L3), Windows 11 10.0.26300, MSVC 19.44.35228 Release, OpenMP vcomp 2.0, effective ISA `avx2_vnni`, impl `brg_matmul:avx2`; no PMU counters.
- Method: `benchdnn --matmul --mode=P --dt=f32 --stag=ab --wtag=ab --dtag=ab --max-ms-per-prb=100`; alternating base/candidate independent processes; per-process min time; paired speedup = median of per-pair `base_min/cand_min`; P8=8 threads mask 0x5555; ALL24=24 mask 0xFFFFFF.
- **M4 B `f5bbea8b63` (config-equivalent to final: 184/184 P8/ALL24 model rows exact match)**:
  - Target 12 shapes: P8 median 1.572x (1.5715x), geo 1.686x, worst 1.123x; ALL24 1.479x (1.4785x), geo 1.555x, worst 1.137x; 12/12 ENABLE.
  - Holdout 15 domain: P8 median 1.327x, geo 1.466x, min 0.982x (12/15 >=1.05x, 0/15 <=0.95x, 12 ENABLE/3 FALLBACK); ALL24 median 1.130x, geo 1.229x, min 0.954x (10/15 >=1.05x, 0/15 <=0.95x, 10 ENABLE/5 FALLBACK).
  - Final regression 92 shapes: P8 median 1.1305x, geo 1.349x, min 0.900x (out-of-domain noise), max 4.669x; ENABLE 52/52 >=1.058x (median 1.496x, min 1.058x), FALLBACK 6 median 1.001x, OUT_OF_DOMAIN 34 median 1.000x. ALL24 median 1.1165x, geo 1.274x, min 0.909x, max 3.291x; ENABLE **47/47** >=1.094x (median 1.488x, min 1.094x), FALLBACK 11 median 1.009x, OUT_OF_DOMAIN 34 median 1.000x.
- **Statistical reconciliation**: M4 1.572x/1.479x are 12-shape target set; M5 1.1305x/1.1165x are 92-shape final matrix (same raw records as M4 rounded 1.131x/1.117x). M5 ALL24 ENABLE 49/49 was a threshold-count miscount over all 92 rows; true ENABLE is 47/47 (two extra rows >=1.094 are non-ENABLE: 48x2048:2048x2368 FALLBACK 1.120x and 1x4096:4096x4096 OUT_OF_DOMAIN 1.109x). P8 52/52 correct. No raw data added/deleted/duplicated.
- **Final source `fd6b6179b3` M6 targeted retest (evidence/m6/perf, 5 pairs x 11 shapes P8/ALL24 + 9-pair negative)**:
  - P8: target3 median 1.221x (min 1.098x, max 2.742x); fallback5 median 1.016x (min 0.985x, max 1.061x); non-target2 1.005x/1.010x.
  - ALL24: target3 median 1.667x (min 1.446x, max 2.115x); fallback5 median 1.009x (min 0.940x, max 1.068x); non-target2 1.000x/0.996x; 9-pair `2x2048:2048x2304` fallback 0.964x (range 0.755–1.159x, same-path sub-ms noise; M4 9-pair 0.995x).
- Negative closeout: A-era severe regressions removed by generic fallback: `2x2048x2304` ALL24 0.524x/0.536x -> B 0.995x (M4 9p) / final 0.964x (9p noise); P8 0.821x -> 1.006x / 1.034x; G1 `16x2056x2312` E8 0.849->0.969, MIX16 0.839->1.024, ALL24 0.953->1.026, DEFAULT 0.950->1.034; `6x3072x2368` ALL24 0.878->1.002/1.068; `20x2056x2368` ALL24 0.950->0.971/1.009. Accepted trade-offs: `12x2304x2560` P8 1.621x->~1.0, `6x3072x2368` P8 1.173x->~1.0, `16x2056x2312` P8/P16/T2 wins sacrificed, `20x2056x2304` ALL24 1.141x sacrificed, `96x2304x2528` ALL24 1.148x->~1.003x.
- **Cache-unknown fallback** verified in M6 diagnostic worktree (test-only level-3 query override, not committed): control ENABLE scratchpad 2,102,528 B; unknown cache fallback scratchpad 5,248 B equal clean baseline, FP64 reference PASS.
- **Config equivalence**: final source vs M4 B on 92 shapes x P8/ALL24: 184/184 rows exact match (hit/use_buffer_b/blocking/chunks/LDB/wei_n_blk/copy calls/bytes/scratchpad), 0 mismatches.

## Final verification (M6, final source unless noted)

- Release rebuild available (DLL SHA256 `308D1B...`); Debug rebuilt with M5-01 (DLL `09639C...`, refreshed in test dirs).
- `test_matmul` Release 47 passed/17 skipped/0 failed; Debug 47/17/0; `test_gemm_f32` Release 117/2/0; Debug 117/2/0; `api-c` Release/Debug exit 0; benchdnn smoke 2/2 PASS (target ENABLE + non-domain) log `evidence/m6/benchdnn_smoke_release.log`.
- Final-source correctness: 41 PASS probes + 2 DOCUMENTED upstream non-zero offset entries; 24/24 numerical modes PASS (max_tol_ratio 0.00768894); 38/38 benchdnn parity ok (2 expected upstream zero-point rejections identical baseline); 35 config rows; 12 thread-sweep rows.
- Final-source memory safety: 82/82 PASS (69 guard + 3 unaligned + 10 user scratchpad). Concurrency: 7/7 PASS.
- Historical M4 B evidence retained: ASan 12 checks PASS (host C++ instrumented; JIT uninstrumented caveat), M2 regression 216/216 PASS, upstream smoke 250 tests (131P/113S/6 MISTRUSTED ref_int8/0 policy/0F), shapes_2d 10/10, bitwise 4/4, ctest 2/2, Debug benchdnn 3/3.
- Unified test matrix: `docs/project05/evidence/m6/test_matrix.csv` (20 rows): PASS 1135, FAIL 2 (expected upstream f32 zero-point rejection parity; not a regression), SKIP 154, MISTRUSTED 6, UNIMPLEMENTED 2, DOCUMENTED 4.
- Demo: `scripts/project05/run_demo.ps1` builds `tools/project05/demo`, uses actual enhanced DLL vs clean upstream baseline; `DEMO_STATUS=PASS`; evidence `evidence/m6/demo/demo_results.txt` (target ENABLE 1.594x single-run; historical negative FALLBACK scratchpad 5248; non-target NOT_APPLICABLE scratchpads equal; all FP64 correctness PASS). Demo is illustrative, not formal benchmark.
- Defect register: P0/P1/P2 none. P3 M5-01 fixed in `fd6b6179b3`; P3-02 open accepted cosmetic verbose reason label (`reason=cache_resident_low_compute` reused for cache-unknown fallback; fields l3_bytes=0/min_flops=0.0 distinguish; no behavior impact).

## Repository state and delivery

- Workspace: repository root; branch `project05/main`.
- Remotes: `upstream` = `https://github.com/uxlfoundation/oneDNN.git` (untouched); `origin` = `git@github.com:wangwangscodeheart/oneDNN-CPU-Performance-Engineering.git` (was empty at M6 start; M6 pushes `project05/main` and `project05-v1.0.0` without force).
- M6 delivery content commit `b0bf5ace454db9bb1fbd3a7e4ab83f98e17e9341` and final seal commit (tag `project05-v1.0.0` target) recorded in `docs/project05/audit/FINAL_ACCEPTANCE_SUMMARY.json`, `docs/project05/evidence/m6/git_remote_verification.txt`, and final delivery output. Tag `project05-v1.0.0` annotated on final seal commit; remote branch/tag SHA verified equal local after push.
- Default branch: `project05/main` verified via `git ls-remote --symref origin HEAD` after branch push; no manual GitHub setting required.
- CI: **NOT RUN** (no GitHub API/gh credential verification; no local CI execution; upstream CI results not reused).
- `.idea/` remains untracked pre-existing metadata. No build artifacts/PDB/EXE/DLL/temp worktrees/diagnostic binaries/secrets committed; evidence retained. `LICENSE`, NOTICE, upstream README preserved with PROJECT 05 Chinese entry block at top.
- Working tree target: clean except untracked `.idea/`; all M6 delivery files committed and pushed.

## Accepted limitations (unchanged)

- Single physical host i7-14650HX / Windows 11 / MSVC 19.44 / OpenMP vcomp 2.0; no second AVX2 hardware, no Linux/WSL distro, no GCC/Clang/UBSan/TSan/TBB; cross-platform template unexecuted; no universal AVX2 performance claim.
- No hardware PMU/perf counters; cache/DRAM/IPC interpretations are mechanism hypotheses supported by config/software counts and timings, not hardware counters.
- `l3_bytes` uses `hardware_concurrency()` (24 logical) not affinity mask (overestimates per-process share under P8/P16); `get_num_cores()=12` is imperfect hybrid physical-core proxy used only for 8→16 threshold.
- Sub-ms shapes have process/thermal/layout noise; fallback same-path 5-pair batch medians can vary ±5–12%; U-U 9-pair noise floor 0.972–1.026; single-pair tails up to ±20%.
- Copy path costs: per-thread 256 KiB scratchpad (`nthr*262,784+256 B`; ALL24 6.3 MB), cached create +4–6 µs, cold create 0.38–0.47 ms; one-shot small shapes may not amortize.
- Upstream pre-existing limitations retained: non-zero submemory offsets unsupported (baseline=candidate failure; excluded by zero_offset guard; 2 gtest skips), f32 zero points rejected, packed sparse/dropout/tail cases SKIP on this path; ASan covers host C++ only (JIT uninstrumented), not a race detector; guard/canary covers tested edges but not formal proof of all JIT addresses.
- Build verbose version stamp reflects configure-time HEAD (`v3.14.1 (commit 4db28466...)` for existing builds); source commits/binary SHA256/config model/logs are authoritative. Upstream CMakeLists version 3.14.1 at tag v3.14.2 is an observed upstream detail.
- P3-02 diagnostic reason label reuse (cosmetic, accepted, source frozen).

## Authorized / unauthorized items (final)

- M6 authorization completed: final source freeze, stats reconciliation, boundary matrix, demo, docs, repo cleanup, push to personal origin, annotated tag `project05-v1.0.0`, final seal.
- Prohibited and not done: upstream push, force push/history rewrite, new optimization direction, adaptive threading, blocking/BRGEMM/Xbyak rewrite, AVX-512/BF16/INT8/GPU work, API/ABI change, benchmark hardcoding, deleting adverse evidence, touching other projects.
- Engineering development stops after M6 delivery; no M7/new features.
