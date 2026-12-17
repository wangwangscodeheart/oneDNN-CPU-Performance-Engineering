# PROJECT_STATE.md

## Current stage

- Stage: **M2 complete — awaiting review and M3 authorization**.
- Gate result: **PASS — READY FOR M3 CORRECTNESS HARDENING** (see `docs/project05/PROJECT05_M2_IMPLEMENTATION.md`, sections A–S).
- Formal branch `project05/main`: contains the M2 core change in `src/cpu/x64/matmul/brgemm_matmul_utils.cpp` only (+62 lines, 0 deletions) and local checkpoint commits on top of fixed upstream `v3.14.2`; nothing pushed.
- M1 experiment worktree `D:\_w05_m1_exp` remains isolated outside the formal branch (refreshed with formal predicate for F5 diagnostics only; no M1 env/instrumentation in formal code).
- Environment limitations unchanged: Windows-only MSVC toolchain, no WSL distro, no hardware PMU/perf counters, benchdnn Windows timer has no cycles.

## Repository state

- Workspace: `D:\oneDNN-CPU-Performance-Engineering`.
- Upstream: `https://github.com/uxlfoundation/oneDNN.git`.
- Fixed baseline version: tag `v3.14.2`, commit `4db284662a37cf46401655b5ee99391d9de52c00`.
- Local branch: `project05/main` (M0/M1/M2 local commits on top of fixed tag; upstream history preserved; no history rewrite/force push).
- Remotes:
  - `upstream` = `https://github.com/uxlfoundation/oneDNN.git` (not modified)
  - `origin` = `git@github.com:wangwangscodeheart/oneDNN-CPU-Performance-Engineering.git` (SSH auth works; repository empty/unpushed; no Release tag created).
- Local commits: M0/M1/M2 project materials checkpoint `a176e2db99` + formal source checkpoint `b0a357a25dddba1986ab241477d6f8293cd1a7f3` (`cpu: x64: refine AVX2 f32 matmul B-buffer policy for small-M shapes`) + state/docs record commit. `.idea/` remains untracked pre-existing metadata; build directories ignored by upstream `.gitignore`.
- Build directories: `build/win-release`, `build/win-debug`, `build/baseline-v3.14.2`, `build/win-asan`, `build/tools/cpu-probe`, `build/tools/m1-probe`, `build/tools/m1-probe-exp`, `build/tools/m1-probe-exp-baseline`, `build/tools/m2-probe`, `build/tools/m2-probe-baseline`.
- Isolated worktree: `D:\_w05_m1_exp` (detached `4db284662a`, diagnostic build with formal predicate + M1 counters; not part of formal source commit).

## Confirmed environment

- CPU: Intel Core i7-14650HX, family 6 model 183 stepping 1; 8 P-cores with SMT (logical 0–15) + 8 E-cores (logical 16–23); 24 logical CPUs, 1 NUMA node.
- Actual ISA: SSE4.2/AVX/AVX2/FMA/F16C/AVX-VNNI supported; AVX-512 and AMX not supported.
- Caches: 64 B line; P L1d 48 KB 12-way, L1i 32 KB 8-way, L2 2 MB/core; E L1d 32 KB 8-way, L1i 64 KB 8-way, L2 4 MB per 4-core cluster; L3 30 MB 12-way shared.
- Memory/OS: 15.71 GiB visible (16 GB DDR5-5600), Windows 11 Home 10.0.26300, Lenovo Legion Y7000P IRX9 (83DG); GPU ignored.
- Toolchain: VS2022 17.14.37 MSVC 19.44.35228 + Windows SDK 10.0.26100.0; CMake 4.4.2; Ninja 1.13.2; Git 2.55.0. No GCC/Clang/GDB/objdump/readelf/perf; no functional Python; WSL2 kernel installed without distro; non-admin. MSVC ASan runtime available (used for `build/win-asan` sample; JIT code uninstrumented).
- oneDNN runtime: CPU-only, OpenMP (MSVC vcomp 2.0), shared library; benchdnn and gtests Release+Debug built.

## Completed M0 tasks (preserved)

1. Workspace/repo takeover; fixed upstream `v3.14.2`, verified SHA; preserved licenses/history and `.idea`.
2. CPUID/topology/OS probe (`tools/project05/cpu_probe`, `evidence/cpu_probe.txt`); toolchain/PMU availability checked.
3. CPU-only Release + Debug builds with benchdnn and targeted tests.
4. Baseline correctness: `api-c` Release/Debug pass; ctest 2/2; `test_matmul` 47 passed/17 skipped/0 failed both; `test_gemm_f32` 117/2/0; benchdnn smoke 131/113/0, shapes_2d 10/10, GEMV/manual 4/4, Debug 3/3, bitwise 3/3.
5. Traced actual MatMul path (`brg_matmul:avx2`); baseline perf (21+ shapes, thread sweeps, plain vs prepacked, N cliff, GEMV, creation times, JIT dumps); upstream overlap check; M0 report.

## Completed M1 tasks (2026-12-17; preserved)

1. AVX2 FP32 MatMul complete source call chain (creation/config → JIT → execution); `use_buffer_b` responsibilities/matrix (14 questions); plain/tail compaction vs mandatory layout/conversion paths.
2. Isolated diagnostic experiments: fair plain vs prepacked lifecycle, software copy/BRGEMM counters, blocking sensitivity, M_chunk reuse, direct-vs-copy N/K/M map, cold/warm cache, thread cause sweep, final policy prototype with interleaved paired A/B.
3. Upstream overlap check (#6671/#6717/#6718 AVX-512 M 64..1024 only; #5894 transA IR GEMV merged; #6177/#6316 binary thread limit); AVX2 path unchanged on main.
4. Deliverables: `docs/project05/PROJECT05_M1_DESIGN.md`, `evidence/m1/README.md` and raw data, updated PERF/STATE. Gate PASS — READY FOR M2.

## Completed M2 tasks (2026-12-17)

1. Phase A: independently reviewed actual M1 prototype diff; found and documented differences: prototype had no `M_chunks==1` guard (and M_chunks>1 shapes measured 1.11–3.27x wins), no attr/plain-tag/zero-offset guards, and ran before heuristic; formal implementation adds safety guards and runs post-heuristic.
2. Phase B: proved configuration order; helper runs after `compute_blocking_heuristic` (line 2625) and before wei_n_blk adjustment (2636), LDB (2671), init_aux_values (2692), LDB2 (2788), verbose diagnostic (2801), return; no consumer between original assignment 2440 and 2625 uses `bgmmc.use_buffer_b`; downstream scratchpad booking (3161), copy kernel creation (cpp 593), JIT descriptors (`LDB`) and execution pointers all see the final flag; `M_chunks` is computed in init_aux_values and never read early (predicate does not use it).
3. Phase C: implemented formal change in `src/cpu/x64/matmul/brgemm_matmul_utils.cpp` only (+62 lines): helper `should_enable_avx2_f32_plain_b_copy`, zero-offset check + post-heuristic `use_buffer_b=true`, opt-in `ONEDNN_VERBOSE=dispatch` diagnostic line. Predicate: avx2, f32 explicit src/wei/dst/acc, 2D batch-1 static, non-GEMV, plain src/wei/dst, not blocked/transposed/treat_A_as_plain, default attrs (no bias/reduce/sum/eltwise/binary/scales/decompression/sparse/s8s8/ZP), `1<M<=256`, `N>=2304`, `K>=2048`, `N%8==0`, non-pow2, zero offsets. No M_chunks restriction (proto-validated); no hpp/API/ABI/JIT/blocking changes.
4. Phase D/E: formal correctness matrix 36 cases × 6 thread configs (1t/T2/T4/P8/ALL24/default) all pass with expected hit/fallback; independent FP64 probe 47 PASS plus thread probes 20 PASS (repeat bitwise identical, weight-change and input-unchanged checks); guard-page tests 6/6 PASS (exact end-of-B guard pages incl. N/K tails); padded plain A/B/C stride probes PASS and hit; non-zero offset documented pre-existing upstream unsupported (baseline/candidate identical) and excluded via zero_offset; Debug build tests pass; ASan build sample 4/4 pass with no report (JIT-uninstrumented/link-warning caveat); gtests/api-c/ctest/benchdnn smoke/shapes_2d/bitwise/Debug samples pass with same historical skip counts; no upstream tests modified.
5. Phase F: formal paired interleaved performance (baseline clean v3.14.2 binaries vs formal Release): P8 target 1.025–3.575x medians (32x4096x4104 1.108x, 4112 1.328x, 4160 1.532x, 3072 2.820x, 6144 3.575x, 64/128/256x4104 1.353/1.296/1.103x); ALL24 target medians all improve (1.057–2.970x); predefined independent validation P8 1.064–2.437x, ALL24 1.149–2.760x except 16x2056x2312 0.956x adverse sample; 1t medians 1.038–2.375x; non-target 7-pair recheck and layout/dtype/GEMV paths statistically unchanged (~0.98–1.02x; initial 3-pair 0.93x pow2 was noise); mechanism diagnostics confirm copy 0→call/bytes, LDB N→64, scratchpad 0→2 MiB, blocking/BRGEMM calls unchanged, fallback/pow2/tail behavior preserved.
6. Phase G/H: formal diff reviewed (`git diff --check` clean; 1 file +62/0; no env/temp instrumentation; verbose diagnostic gated); docs updated; local checkpoint commits created (source commit `b0a357a25dddba1986ab241477d6f8293cd1a7f3`, materials commit `a176e2db99`); nothing pushed; gate PASS — READY FOR M3 CORRECTNESS HARDENING.

## Key confirmed findings (M0–M2)

- Effective ISA `avx2_vnni`; f32 MatMul uses `brgemm_matmul_t<avx2>` (`brg_matmul:avx2`); blocking heuristic `compute_blocking_heuristic_avx2_f32` has no B-traffic model; `use_buffer_b()` originally copies plain f32 AVX2 B only for pow2 N>=128 or SIMD-tail N%8!=0.
- Formal M2 adds copy-B for plain f32 AVX2 static 2D batch-1 plain default-attr zero-offset `1<M<=256`, `N>=2304`, `K>=2048`, `N%8==0`, non-pow2 N. It normalizes B to compact per-thread panels (`LDB=64`, 256 KiB/thread, 2 MiB at 8 threads; n-tails zero-padded), copying once per (M chunk, N block, K block); M_chunks>1 shapes copy B per chunk and still win (1.10–3.27x measured).
- Formal diagnostics: `32x4096:4096x4104` P8 baseline use_buffer_b=0, LDB=4104, 0 copies, scratchpad B=0 → candidate use_buffer_b=1, LDB=64, 260 copy calls, 68,157,440 software bytes, scratchpad 2,097,152 B, BRGEMM calls 260 and blocking M_blk=32/N_blk=64/K_blk=1024/M_chunks=1 unchanged. Software bytes are kernel counts, not DRAM/cache traffic (no PMU).
- Shape thresholds are empirical on this host: N=2056 excluded (copy loses ~3–5%), N>=2304 wins (1.28–3.74x map), K=512/1024 loses ~3–4%, K>=2048 wins, M<=256 selected with M>256 excluded; non-pow2/tail/pow2 preserved.
- Independent FP64 reference probes sample full small shapes/target corners/tails; tolerance bound `4*K*u*sum_abs`; max tol ratio ~2.5e-4; repeat executions bitwise identical; weight changes between executions pass; inputs unmodified; A/B/C padded plain strides pass; non-zero offset pre-existing unsupported.
- Non-target paths: transposed/prepacked/batch3d/bf16/GEMV path-identical no new-policy hit; 7-pair perf ratios ~1.0 (no regression trend); pow2/small/large-M non-target recheck ~0.98–1.02x. One ALL24 validation sample 16x2056x2312 measured 0.956x (range 0.915–0.983) while P8 1.064x; recorded for M3.
- ASan/guard-page: ASan sample passes no report; JIT kernel code uninstrumented by ASan and link emitted LNK4044 warning (`/fsanitize=address` linker flag ignored), so guard-page exact-end probes + Debug + address/config analysis are primary JIT safety evidence; no confirmed memory safety defect.

## Candidates / decisions

1. **Implemented primary (M2) — AVX2 f32 plain-weight large/irregular-N B-buffer policy extension.** Minimal config-only helper/call in `brgemm_matmul_utils.cpp`; no M_chunks restriction (prototype-consistent after validation); full fallback preserves upstream.
2. **Deferred secondary — adaptive thread-count selection:** real small/medium shape upside but runtime/portability complexity; not implemented.
3. **Research-only — hybrid P/E-aware execution policy:** portability/upstream issue #1844 conflict; not selected.
4. **Rejected:** GEMV transA optimization (upstream #5894 duplicate); blocking heuristic change (Scheme C) and M_chunk B-copy reuse (Scheme B) rejected by M1/M2 evidence.

## Evidence index (key)

- M0: `docs/project05/PROJECT05_M0_REPORT.md`, `docs/project05/PERFORMANCE.md` sections 1–10, `docs/project05/evidence/*`.
- M1: `docs/project05/PROJECT05_M1_DESIGN.md`, `docs/project05/evidence/m1/README.md` + raw data/tools.
- M2: `docs/project05/PROJECT05_M2_IMPLEMENTATION.md`, `docs/project05/PERFORMANCE.md` section 12, `docs/project05/evidence/m2/README.md` (index); headline files: `summary_m2_target_P8.txt`, `summary_m2_target_ALL24.txt`, `summary_m2_valid_P8/ALL24/1t.txt`, `summary_m2_nontarget_P8.txt`, `summary_m2_recheck_P8.txt`, `summary_paths_m2.txt`, `diag_formal_vs_baseline.txt`, `config_validation_all.txt`, `summary_m2_probe.txt`, `probe_threads_m2.log`, `regression_m2_reg*.csv`, `gtest_*_m2.log`, `benchdnn_*_m2.log`, `summary_mchunks_proto.txt`.
- M2 tooling/scripts: `tools/project05/m2_probe/`, `scripts/project05/run_m2_regression.ps1`, `run_m2_probes.ps1`, `run_m2_ab_bins.ps1`, `summarize_m2_ab.ps1`, `m2_shapes_*.txt`, `run_baseline.ps1`, `run_m1_ab.ps1`.

## Known issues / limitations / risks

- No Linux/WSL distro; Windows MSVC only; no PMU/perf counters (software counts only, explicitly not DRAM/cache traffic; benchdnn Windows timer lacks cycles).
- Measurement noise: laptop turbo/thermal/background; plain direct-B path allocation/stride-sensitive; sequential runs drift ~3–6%; M2 final numbers use 5 interleaved alternating pairs (3 pairs for 1t/non-target; 7 pairs for recheck/paths). Target 32x4104 paired range 0.989–1.795x includes fast-baseline noise; median 1.108x.
- Thresholds `M<=256`, `N>=2304`, `K>=2048` empirical on this host; cross-hardware risk; source comment/design state not optimal for all AVX2 CPUs. M3 may refine or validate on other hardware.
- M_chunks>1 enables repeated copies (e.g., 256x4096x4104 copies 545,259,520 software bytes = 8×B; measured 1.103x win); possible untested M/thread splits risk; M>256 excluded.
- ALL24 validation shape `16x2056:2056x2312` measured 0.956x (range 0.915–0.983) despite P8 1.064x; small repeatable adverse sample for M3.
- Primitive creation ctime +~4–6 µs on hit shapes (copy kernel JIT); negligible for target sizes, relevant for tiny shapes not in policy domain.
- Non-zero submemory offsets unsupported by upstream brgemm matmul (gtest skip; baseline/candidate identical probe failures); policy guarded by zero_offset()==0; not fixed in M2. Padded plain row strides supported/hit and verified.
- ASan build exists (`build/win-asan`) and sample passes; JIT code uninstrumented and link warning LNK4044 ignored explicit `/fsanitize=address`; guard-page probes + Debug provide JIT safety evidence. No confirmed memory safety defect.
- Bias/post-ops/scales/ZP/runtime/transposed/prepacked/batch paths excluded from new policy and verified unchanged via original path; upstream active (#6671 AVX-512 family; monitor for AVX2 extension).
- Origin empty/unpushed; no Release tag; `.idea/` untracked.

## Next stage tasks (M3 — not yet authorized)

1. Correctness hardening: expand boundary/tail/attr/runtime/prepacked/transposed/padded-stride/offset-rejection matrix; concurrency per upstream primitive contract; bitwise/reference checks; consider persistent regression input file.
2. Investigate ALL24 `16x2056:2056x2312` ~4.4% adverse sample and M_chunks>1 copy-overhead/thread interplay; refine guard/cost model only with reproducible evidence (no benchmark-specific shape lists).
3. Cross-hardware/API/runtime validation if available (non-hybrid/other AVX2, TBB/threadpool, Linux/GCC/Clang/ASan/UBSan/TSan); recalibrate thresholds/cost model using cache/runtime info without product-name hardcoding.
4. M4 performance audit: extensive independent processes/paired runs over target+validation+non-target matrices, thread configs, cold/warm cache, creation/reuse cost; final report; re-check upstream overlap/#6671 family.
5. Keep guard-page/ASan/Debug regression and verbose diagnostic method; review verbose line upstream style; ensure no experimental env/instrumentation enters formal branch; await authorization before push/tag.

## Unauthorized items (do not perform without explicit approval)

- Pushing to origin/upstream or creating a Release tag; force-pushing/rewriting history.
- Modifying upstream tests/assertions to lower requirements; loosening tolerances.
- Rewriting BRGEMM/JIT microkernels, touching other ISAs/dtypes/GPU, blocking heuristic refactor, adaptive threading, new third-party deps, BIOS/system global changes, other project repos (老大/老三/老六).
- Starting M3/M4 implementation before formal authorization.
