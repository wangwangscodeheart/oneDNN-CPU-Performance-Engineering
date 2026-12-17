# PROJECT_STATE.md

## Current stage

- Stage: **M3 complete - awaiting review and M4 authorization**.
- Gate result: **PASS - READY FOR M4 PERFORMANCE AUDIT** (see `docs/project05/PROJECT05_M3_HARDENING.md`, sections A-R). Correctness/memory/concurrency hardening passed; residual performance-domain limitations (small-M/cache-resident/high-thread corner and G1 ALL24/E8/MIX16) are documented as M4 audit inputs.
- Formal branch `project05/main`: M2 core change in `src/cpu/x64/matmul/brgemm_matmul_utils.cpp` only (+62/-0 vs fixed upstream) remains **unchanged in M3** (`git diff b0a357a25d -- src` empty). M3 adds only tools/scripts/evidence/docs; all commits local-only, nothing pushed, no Release tag.
- Mechanism (authoritative): within the verified AVX2 FP32 Plain-Weight MatMul applicability domain, actively enable the existing B-copy/B-buffer compute path to improve BRGEMM efficiency through a compact weight layout. It adds copy calls/software bytes/per-thread scratchpad/creation JIT cost; not a reduction of B-copy, not weight-packing elimination, not a new SIMD microkernel/JIT rewrite/blocking-heuristic redesign.
- M1 experiment worktree `D:\_w05_m1_exp` remains isolated outside the formal branch (used only for diagnostic software copy counters in M3; no diagnostic env/instrumentation in formal code).
- Environment limitations unchanged: Windows-only MSVC toolchain, no WSL distro, no hardware PMU/perf counters, benchdnn Windows timer has no cycles; no Linux/GCC/Clang/UBSan/TSan/TBB runtime available.

## Repository state

- Workspace: `D:\oneDNN-CPU-Performance-Engineering`.
- Upstream: `https://github.com/uxlfoundation/oneDNN.git`; fixed baseline tag `v3.14.2`, commit `4db284662a37cf46401655b5ee99391d9de52c00`.
- Local branch: `project05/main`; upstream history preserved; no force push/rewrite.
- Remotes:
  - `upstream` = `https://github.com/uxlfoundation/oneDNN.git` (not modified)
  - `origin` = `git@github.com:wangwangscodeheart/oneDNN-CPU-Performance-Engineering.git` (local-only M2/M3 commits; not pushed; no Release tag)
- Local commits:
  - M2 formal source: `b0a357a25dddba1986ab241477d6f8293cd1a7f3`
  - M2 final record: `ee3452cff9afcde50936f6df38d453f217163e57`
  - M3 test assets/evidence checkpoint: `d46dc23910230db3a23790511e9061585bf3c0d8` (`project05: add M3 correctness hardening tools and evidence`)
  - M3 documentation/report: `1d943b33b6759a080aceaad895f5f2f0aaf9eaf0` (`docs: record PROJECT 05 M3 hardening report and state`)
  - Final M3 state/record follow-up commit is the HEAD after this update on `project05/main`.
- `.idea/` remains untracked pre-existing metadata; build directories ignored by upstream `.gitignore`.
- Build directories: `build/win-release`, `build/win-debug`, `build/baseline-v3.14.2`, `build/win-asan`, `build/tools/cpu-probe`, `build/tools/m1-probe*`, `build/tools/m2-probe`, `build/tools/m2-probe-baseline`, `build/tools/m2-probe-asan`, `build/tools/asan-negative-control`.

## Confirmed environment

- CPU: Intel Core i7-14650HX (family 6 model 183 stepping 1): 8 P-cores with SMT (logical 0-15) + 8 E-cores (logical 16-23), 24 logical CPUs, 1 NUMA node; effective ISA `avx2_vnni`; no AVX-512/AMX.
- Caches: 64 B line; P L1d 48 KB 12-way, L1i 32 KB 8-way, L2 2 MB/core; E L1d 32 KB 8-way, L1i 64 KB 8-way, L2 4 MB shared per 4 E-cores; L3 30 MB 12-way shared.
- Memory/OS: 16 GB DDR5-5600 (15.71 GiB visible), Windows 11 Home 10.0.26300, Lenovo Legion Y7000P IRX9 (83DG); GPU ignored.
- Toolchain: VS2022 17.14.37 MSVC 19.44.35228 + Windows SDK 10.0.26100.0; CMake 4.4.2; Ninja 1.13.2; Git 2.55.0. No GCC/Clang/perf/objdump/readelf; WSL2 kernel installed with no distro; non-admin; no usable Python (Windows Store stub); MSVC ASan runtime available.
- oneDNN runtime: CPU-only, OpenMP (MSVC vcomp 2.0), shared library; `ONEDNN_ENABLE_CONCURRENT_EXEC=OFF` (default); benchdnn/gtests Release+Debug built; ASan build exists.

## Completed M0-M2 tasks (preserved)

- M0: takeover/environment/fixed baseline; builds/tests; traced `brg_matmul:avx2` path; baseline perf/duplicate/overlap analysis. Report `docs/project05/PROJECT05_M0_REPORT.md`.
- M1: mechanism design/prototype experiments; isolated diagnostic worktree; policy prototype; upstream overlap check; report `PROJECT05_M1_DESIGN.md`.
- M2: formal +62/-0 core change in `brgemm_matmul_utils.cpp` (`should_enable_avx2_f32_plain_b_copy`, zero-offset guard, post-heuristic `use_buffer_b=true`, opt-in `ONEDNN_VERBOSE=dispatch` diagnostic); 36x6=216 regression pass; FP64 probes; guard pages; ASan sample; paired performance; report `PROJECT05_M2_IMPLEMENTATION.md`.

## Completed M3 tasks (2026-12-17)

1. **Phase A independent review**: reviewed actual M2 diff/call chain (utils.cpp 1692-1720 helper, 2622-2629 call, 2801-2813 diagnostic; hpp 372-417; cpp 593/766-817/1546-1615/1740-2269; copy_utils 4621-4825). Verified all predicates, call ordering, all `use_buffer_b` reads/writes, blocking consistency, LDB/LDB2, B-stride vs real descriptor, scratchpad size/per-thread offsets, copy-kernel and BRGEMM descriptor conditions, execution address selection, N/K tails, diagnostic ambiguity (line only on original false->true flip; pow2 control no line), non-target preservation. No uninitialized member/stale config/overflow/size_t/noexcept/capacity defect; no core source repair needed.
2. **Phase B M_chunks domain**: source proof (M_chunk_size=1, `M_chunks=div_up(M,M_blk)`), per-thread buffer ownership/disjoint offsets, copy once per (mc,nc,kb); config matrix 35 rows across 1t/T2/T4/P8/ALL24 (actual M_chunks 1,2,3,4,7,8; M_blk 256/128/64/32/37 etc.; scratchpad `nthr*262,784+256` B); FP64 reference for all M_chunks configs; same-PD thread sweep created at 24t (M_chunks=7, 6,307,072 B) and 8t (M_chunks=8, 2,102,528 B) executed 1/2/4/8/24 threads all PASS; guard/userscratch/concurrency include M_chunks>1; G3 all positive. Decision: keep M_chunks>1 (do not restore M1 design-summary M_chunks==1 restriction); no cost constraint added.
3. **Phase C correctness**: 59 probe checks (M/N/K/block/pow2/tail/large boundaries M=1..257, N=2296..16384, K=2047..8193, N=12288/K=8192 hit), 24 numerical mode runs (identity exact, all-pos/all-neg/mixed/cancellation/subnormal-in/subnormal-out/NaN-Inf all PASS, max_tol_ratio <=0.00769, baseline parity for modes 9-11 identical metrics), 36 benchdnn descriptor/attribute parity cases PASS/expected hit; 216-case regression all PASS; no tolerance loosened; MXCSR FTZ/DAZ control bits unset; zero points f32 upstream rejected, dropout/packed-sparse/dtag ba upstream skip, decompression/scales/bias/post-ops no new hit, fpmath bf16/acc relaxed inert for AVX2 f32 (hit PASS), non-zero offset pre-existing upstream limitation excluded by zero_offset guard.
4. **Phase D JIT memory safety**: extended probe guard A/B/C both edges (prefix/trailing canaries), padded-stride descriptors using `md.get_size()` upstream contract, unaligned pointers (off 1/3), tails K/N/M, M_chunks 7/8 with 1t/P8/ALL24, user scratchpad guarded total allocation both edges, inputs unchanged bitwise; 79/79 rows PASS (66 guard rows: 54 base/tail/M_chunks/thread rows + 12 padded-stride rows; 3 unaligned; 10 user-scratchpad), hit=true all, canary_ok=1, inputs_unchanged=1, pad_modified=0; address/capacity formula proof; scope limitation documented (cannot prove all JIT instructions; JIT not ASan-instrumented).
5. **Phase E ASan**: verified existing ASan build imports `clang_rt.asan_dynamic-x86_64.dll`/`__asan_report` in dnnl.dll & benchdnn.exe and object instrumentation (utils 8435, matmul 40407, copy_utils 18125 __asan relocations); built minimal negative control compile-only `/fsanitize=address` (no LNK4044; LNK4302 only) — clean rc=0 no report, deliberate heap-buffer-overflow rc=1 with ASan report; ASan probe 6 cases PASS no report; ASan benchdnn sample PASS. LNK4044 explained (invalid ignored linker flag; compiler defaultlib links runtime); corrected recipe compile-only flag; scope: C++ host code covered, external deps/JIT not; ASan pass != no data races.
6. **Phase F concurrency/scratchpad**: read upstream scratchpad/thread-safety contract; tested in supported scope: independent primitives with library scratchpad created/executed in own threads (OMP=1 and OMP=8, varied shapes incl. tails/M+31/M+64, repeated create/destroy, weight changes) and one shared primitive with distinct per-worker user scratchpads/streams (OMP=1/2/8/24, 64-byte scratch canaries) — 6 scenarios all PASS, full FP64 outputs, inputs unchanged, explicit mutex/CV barrier, bounded cycles; forbidden shared/lib scratchpad concurrent modes not tested/promised.
7. **Phase G adverse perf**: G1 ALL24 reproduced 0.947x (0.829-1.052, P8 1.070x, T4 1.155x, P16 1.481x, E8 0.884x stable, MIX16 0.930x) with identical config/copy volume; G2 M=2..32 x 4096x4104 positive medians P8 1.139-1.528x/ALL24 1.055-1.485x with noisy pairs; G3 M_chunks 1/2/4/7/8 copies 260..2080 calls/68..545 MB all positive 1.139-1.619x; G4 new independent validation P8 9/10 positive (1.057-4.641x) + negative 2x2048x2304 0.821x, ALL24 7/10 positive (1.118-3.134x) + negatives 2x2048x2304 0.524x, 6x3072x2368 0.867x, 20x2056x2368 0.911x (small-M/cache-resident-B/high-thread corner); controls unchanged; no portable general cost guard justified; no shape blacklist/overfit tuning; residual performance limitation carried to M4.
8. **Phase H-K**: cross-hardware limitations documented (single host; WSL/no GCC/Clang/TSan/UBSan); test assets long-term in `tools/project05/m2_probe` (extended), `tools/project05/asan_negative_control`, `scripts/project05/run_m3_*.ps1`, `m3_shapes_*.txt`, evidence `docs/project05/evidence/m3/README.md`; updated `PROJECT05_M3_HARDENING.md` and `PERFORMANCE.md` section 13; corrected historical `M_chunks==1` wording.

## Key confirmed findings (M0-M3)

- Effective ISA `avx2_vnni`; f32 MatMul uses `brgemm_matmul_t<avx2>` (`brg_matmul:avx2`). M2 predicate flips `use_buffer_b` false->true only for AVX2 f32 plain static 2D batch-1 default-attr zero-offset `1<M<=256`, `N>=2304`, `K>=2048`, `N%8==0`, non-pow2 N. Existing pow2/tail copy paths are not misclassified (no new diagnostic line).
- Compact copy gives LDB=64, 256 KiB/thread (scratchpad total `nthr*262,784+256` B), copies once per (M chunk, N block, K block); calls/bytes match diagnostic counters all M_chunks configs.
- FP64 reference bound `4*K*u*sum_abs + abs_floor`; max tolerance ratio <=0.00769 across all new modes/boundaries; repeats bitwise identical (`repeat_max_diff=0`); weight change/input unchanged pass; padded plain A/B/C, unaligned pointers, tails, M_chunks 1,2,3,4,7,8 pass; nonzero offsets remain upstream-unsupported and excluded by guard.
- JIT edge safety evidence: 79 guard/canary/user-scratchpad/unaligned tests all PASS with no access violation, both-edge guards, inputs unchanged, C padding untouched; guard contract uses `md.size()` for padded descriptors; internal buffer offsets/bounds proven by source/formula; JIT uninstrumented by ASan.
- ASan truly active: instrumentation/imports verified; negative control detects heap-buffer-overflow and exits 1; ASan probe/benchdnn pass; LNK4044 from redundant link flag, compile-only recipe avoids it.
- Concurrency contract verified for independent primitives (library scratchpad per-thread execution) and shared primitive with distinct user scratchpads; 6 scenarios PASS, no races/cross-talk/scratchpad overlap observed in tested scope; forbidden shared-scratchpad modes not promised.
- Performance: majority of target/validation shapes strongly positive (up to 4.6x M3 validation, 5.25x M2 target); adverse samples reproduced/controlled: G1 ALL24 0.947x/E8 0.884x/MIX16 0.930x on 16x2056x2312 (P8 +7%); G4 small-M/cache-resident/high-thread corner worst 0.524x ALL24 (2x2048x2304) and 0.821x P8; threshold guard not changed in M3, carried as documented P2-class performance limitation for M4 with fresh-validation requirement. No correctness/memory/concurrency defects confirmed in core change.

## Known issues / limitations / risks

- No Linux/WSL distro; MSVC/Windows-only; OpenMP vcomp only; no PMU/perf counters; no GCC/Clang/UBSan/TSan/TBB; cross-hardware performance claims unsupported (single hybrid i7-14650HX). WSL2 same-CPU would not be independent hardware.
- Thresholds `M<=256`, `N>=2304`, `K>=2048`, `N%8==0`, non-pow2 are empirical on this host; cache/stride-sensitive negative corner exists inside domain (G4/G1) and must be addressed/evaluated in M4 with a pre-reserved fresh validation set; no shape blacklists.
- G1/G4 thread-config-specific negative samples remain (ALL24/E8/MIX16 ~6-12% on small-work shapes; 0.524x worst tiny 2x2048x2304 ALL24 with ~0.064 ms absolute delta). These are performance limitations, not correctness/memory defects; documented honestly.
- Measurement noise: laptop turbo/thermal/background; baseline direct-B path allocation/stride variance large at sub-ms sizes; paired 7-process medians/ranges reported; individual outlier pairs exist (raw logs retained). Windows benchdnn has no cycles/PMU.
- Primitive creation cost +~4-6 us on hit shapes due copy-kernel JIT; negligible target-scale but relevant tiny-work shapes.
- Non-zero submemory offsets unsupported upstream (gtest skips + baseline=candidate failing probe; excluded by zero_offset guard); zero points f32 rejected upstream; packed sparse/AMX-only and dropout skipped; transposed C skipped; no upstream test/behavior changed.
- ASan covers C++ host code only; JIT machine code uninstrumented; guard/canary + address analysis provide JIT evidence; ASan does not establish absence of data races.
- Upstream overlap risk: #6671/#6717/#6718 AVX-512-only family, #5894 GEMV transA, #6177/#6316 thread limit; monitor upstream before M4/M5.
- Formal branch has local-only commits; **nothing pushed; no Release tag**; `.idea/` untracked.

## Next stage tasks (M4 - not yet authorized)

1. Address/quantify residual performance domain with a pre-reserved fresh independent validation set: G4 small-M/cache-resident/high-thread negative corner and G1 ALL24/E8/MIX16 losses; evaluate portable cache/stride/copy-cost model without shape blacklists, product-name hardcoding, or train/test overlap; preserve validated wins.
2. Full M4 performance audit: target+validation+non-target matrices across 1t/T2/T4/P8/P16/ALL24/E8/MIX16, M_chunks configs, K/N/tail/working-set/cold-warm/primitive creation/reuse, 7+ paired alternating processes, medians/ranges; re-check upstream overlap.
3. Cross-platform validation if environment becomes available: other AVX2 hardware, Linux GCC/Clang ASan/UBSan/TSan, other threading runtime; adapt Windows guard probe to POSIX mmap/mprotect; no hardware purchase.
4. Keep M3 regression assets (216 matrix, FP64/guard/concurrency/ASan/upstream scripts) in regression loop; final M4 report; no push/tag without explicit authorization.

## Unauthorized items (do not perform without explicit approval)

- Pushing to origin/upstream or creating a Release tag; force-pushing/rewriting history.
- Modifying upstream tests/assertions to lower requirements; loosening tolerances; hiding negative samples.
- New optimization features (second optimization, adaptive thread scheduling, blocking heuristic rewrite, BRGEMM/JIT microkernel rewrite, AVX-512/BF16/INT8/GPU work, API/ABI changes); large unrelated refactors; full oneDNN audit; BIOS/system global changes; hardware purchase; other project repos.
- Starting M4 implementation/performance tuning before formal authorization; using diagnostic env/instrumentation in formal code.
