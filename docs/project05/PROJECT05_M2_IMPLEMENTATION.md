# PROJECT 05 (老五) — M2 Core Execution Path Implementation

**AVX2 FP32 BRGEMM MatMul · Shape-Aware B-Buffer Policy Optimization**

- Date: 2026-12-17
- Fixed upstream baseline: oneDNN `v3.14.2`, commit `4db284662a37cf46401655b5ee99391d9de52c00`
- Branch: `project05/main` (fast-forwarded with local checkpoint commits on top of the fixed tag; no upstream/history rewrite)
- Gate result: **PASS — READY FOR M3 CORRECTNESS HARDENING** (with limitations recorded in P)

---

## A. Repository and source version

- Workspace: `D:\oneDNN-CPU-Performance-Engineering`.
- Before M2 edits, `project05/main` was at `4db284662a37cf46401655b5ee99391d9de52c00` (`v3.14.2`); upstream main was separately fetched only for overlap analysis (`93ab4fc1481648e02e7f88f7aeea087e360ec539`, 2026-12-14).
- Remotes: `upstream` (UXL oneDNN), `origin` = `git@github.com:wangwangscodeheart/oneDNN-CPU-Performance-Engineering.git` (empty/unpushed; nothing pushed; no Release tag).
- M0/M1 baseline build binaries preserved for clean comparison: `build/baseline-v3.14.2/benchdnn.exe` + clean `dnnl.dll` copied before rebuilding formal Release.
- M1 experiment worktree `D:\_w05_m1_exp` remains outside the formal branch; updated only as an independent diagnostic build (formal predicate + M1 counters) for F5. Formal branch contains none of the M1 diagnostics/env switches.

## B. M1 prototype review (actual diff vs M1 summary)

Actual M1 prototype (`D:\_w05_m1_exp`, patch `docs/project05/evidence/m1/exp_worktree_diff.patch`) was reviewed directly:

- Modified file/function: `src/cpu/x64/matmul/brgemm_matmul_utils.cpp`, inside `init_brgemm_matmul_conf` immediately **after** `bgmmc.use_buffer_b = bm_conf_utils.use_buffer_b()` and **before** `prefer_single_thread_avx2_f32` / `compute_blocking_heuristic`.
- Prototype predicate (env `ONEDNN_M1_COPYB_MODE=policy`): `is_f32 && isa==avx2 && !is_gemv && batch==1 && static M/N/K && check_is_plain(wei_tag) && !blocked_B && M>1 && M<=256 && N>=2304 && K>=2048 && N%8==0 && !is_pow2(N)`.
- Prototype also carried measurement-only code: `ONEDNN_M1_DIAG` M1CONF/M1DIAG counters and `ONEDNN_M1_COPYB_MODE/MBLK/NBLK/KBLK/MCHUNK` env overrides plus `M1CONF/M1DIAG` instrumentation. None of this was copied into the formal branch.
- **Discrepancies found and resolved:**
  1. Prototype did **not** check `M_chunks == 1`; M1 design text proposed a post-heuristic `M_chunks == 1` guard. Actual prototype enabled the policy for `M=256,K=4096,N=4104` where the heuristic produces `M_blk=32, M_chunks=8` (and for other `M_chunks>1` shapes). M2 D1 requires these M1 target loads to hit the formal path; fresh prototype-policy measurements (`evidence/m2/summary_mchunks_proto.txt`) show `M_chunks>1` shapes still win: `128x2048:2048x2304` 1.296x, `64x2048:2048x2304` 1.408x, `128x4096:4096x2304` 1.458x, `256x2048:2048x2304` 1.371x, `256x4096:4096x4104` 1.114x, `255x2048:2048x4104` 1.132x, `256x4096:4096x3072` 3.271x. Decision: formal predicate does **not** require `M_chunks==1`; the direct path also traverses B per M chunk, and copy compaction still wins. Actual `M_chunks` values are verified from final config output (section I/J), not inferred from M.
  2. Prototype lacked safety guards for plain src/dst, default attributes, explicit dtype fields and zero memory offset. Formal helper adds these; M1's validated default-attribute plain-`ab` shapes are unchanged.
  3. Prototype applied the policy before the blocking heuristic; formal applies it **after** `compute_blocking_heuristic` and before all dependent derived configuration. Ordering proof in section E; no intermediate consumer reads the flag between the original assignment and the new call (the only reference, line 2443, calls `bm_conf_utils.use_buffer_b()` for f32_f16/f32_bf16 conversion, which is not in the f32 predicate domain).
- Formal placement after the heuristic is safe and lets all downstream B-buffer consumers (wei_n_blk/LDB/LDB2/tails/buffer size/scratchpad/JIT descriptors/copy kernel) be derived from the final `use_buffer_b=true` value.

## C. Actual modified files and functions

Final formal diff (source checkpoint commit, section Q):

- `src/cpu/x64/matmul/brgemm_matmul_utils.cpp` only:
  - added `#include "common/verbose.hpp"`;
  - added `bool should_enable_avx2_f32_plain_b_copy(const brgemm_matmul_conf_t &, const brgemm_matmul_conf_utils_t &)` near line 1692 (after `prefer_single_thread_avx2_f32`);
  - in `init_brgemm_matmul_conf`, after `VCHECK_BG(compute_blocking_heuristic(...))` (line 2619–2620), added zero-offset check + call at lines 2622–2629 setting `bgmmc.use_buffer_b = true` and local `avx2_f32_plain_b_copy_enabled`;
  - at lines 2801–2813, added a `ONEDNN_VERBOSE=dispatch` diagnostic line (guarded by `get_verbose(verbose_t::create_dispatch)`, primitive-creation time only) printing `avx2_f32_plain_b_copy:enabled` and actual `M,N,K,M_blk,N_blk,K_blk,M_chunks,N_chunks,K_chunks,LDB,wei_n_blk,use_buffer_b`.
- No change to `brgemm_matmul_utils.hpp`, `brgemm_matmul.cpp`, copy kernels, BRGEMM/JIT kernels, blocking heuristic, scratchpad booking, tests or public headers/API/ABI. No env vars, no temporary instrumentation; the verbose line is the permanent opt-in diagnostic method (`ONEDNN_VERBOSE=dispatch`).

## D. Formal optimization predicate and legal applicability domain

`should_enable_avx2_f32_plain_b_copy` returns true only when all hold:

1. `bm_conf_utils.is_f32()` and `bgmmc.isa == avx2`;
2. `bgmmc.ndims == 2` and `bgmmc.batch == 1` (2D batch-1 only; ndims/batch final values);
3. not GEMV (`!is_gemv`) and static dimensions (`!is_runtime_M/N/K`);
4. explicit current dtypes all f32: `src_dt/wei_dt/dst_dt/acc_dt == f32`;
5. plain layouts for all three tensors (`check_is_plain(src_tag/wei_tag/dst_tag)`), `!blocked_B`, `!transposed_A/B`, `!treat_A_as_plain`;
6. default attributes: no bias, reduce, sum, eltwise, binary, src/wei/dst scales, wei_decompression, packed_sparse_weights, s8s8_compensation, zero points A/B/C;
7. `M > 1 && M <= 256`; `N >= 2304`; `K >= 2048`;
8. `N % 8 == 0` and `!math::is_pow2(N)`;
9. at call site: `src_d.offset0() == 0 && weights_d.offset0() == 0 && dst_d.offset0() == 0`.

Threshold rationale (empirical on this AVX2 host; source comment states not claimed optimal for all AVX2 CPUs):

- `M<=256`: AVX2 blocking heuristic `max_m_blk=256`; small-M target; `M>1` avoids GEMV; `M>256` excluded (copy repeated per M chunk; measured up to ~9% wins but deferred for risk).
- `N>=2304`, `N%8==0`, non-pow2: pow2 (`N>=128`) and SIMD-tail (`N>64 && N%8!=0`) are already covered by upstream `use_buffer_b()`; M1 direct-vs-copy map showed copy loses at N=128/256/768/1000/2056 and wins strongly from N>=2304 (N=2304 1.28–1.44x, 3072 2.74x, 4104 1.59x, 4160 1.95x, 6144 3.74x). Threshold placed above the N=2056 loss outlier.
- `K>=2048`: K=512/1024 copy loses ~3–4% at N=4104; K=2048 wins ~1.1x, K=4096 ~1.6x, K=8192 ~2.1x.
- Plain layout: `check_is_plain` + `memory_desc_watches` tag matching accepts canonical plain `ab` descriptors including padded row-leading-dimension plain strides; verified by m2_probe strided A/B/C and benchdnn `--strides=:2336x1:` (policy hit, reference pass). `copy_B_wei_stride` comes from actual weights descriptor stride, so copy kernel reads padded plain B correctly. Transposed/blocked/prepacked descriptors fail plain/tag checks and keep original path.
- Non-zero offset: upstream `brgemm_matmul` does not implement `memory_desc` offset0 (M0/M2 `test_gemm_f32` reports `CPU does not support non-zero offsets` and skips 2 tests; m2_probe offset baseline and candidate produce identical wrong values). The new policy is explicitly restricted to `offset0()==0`, so it never claims to support that pre-existing upstream limitation.
- Bias/post-ops/scales/ZP/batch/runtime/transposed/prepacked: excluded from new policy; verified to pass via original path (section I/L).

Fallback contract: if any condition fails, `bgmmc.use_buffer_b` remains the original `bm_conf_utils.use_buffer_b()` value and all downstream config/JIT/execution is unchanged upstream v3.14.2 behavior; no new failure paths, no relaxed argument checks, no public API/config changes. Revert = delete helper/call/verbose block.

## E. Configuration initialization order proof

Exact order in `init_brgemm_matmul_conf` (v3.14.2 + M2 lines):

1. lines 1907–2433: dtype/attr/tag validation, GEMV applicability, `set_or_check_tags`, `set_or_check_B_tag`, flags; `set_default_formats` (2433).
2. 2435–2440: `wei_n_blk`, `blocked_B`, `transposed_B`, original `bgmmc.use_buffer_b = bm_conf_utils.use_buffer_b()`.
3. 2442–2449: f32_f16/f32_bf16 conversion uses `bm_conf_utils.use_buffer_b()` (method call, not the field); out of predicate domain.
4. 2451–2617: tag/stride validation, merge batch dims, `prefer_single_thread_avx2_f32` (2611), `compute_blocking_heuristic` (2619–2620) sets `M_blk,N_blk,K_blk,M_chunk_size,N_chunk_size,K_chunk_size,nthr_k,use_buffer_c,LDA`. Search confirms no read of `bgmmc.use_buffer_b` between 2440 and 2622.
5. **M2 decision lines 2622–2629**: zero-offset check + helper; only flips `bgmmc.use_buffer_b` from false to true; never flips true to false.
6. 2636–2656: `wei_n_blk` adjustment uses the final `use_buffer_b` (if `wei_n_blk>N_blk && N!=N_blk`, rounds `N_blk` up to cacheline granularity via `use_buffer_b`; for target shapes N_blk=64/wei_n_blk=64 -> stays 64; under configs where heuristic chose N_blk=16, final wei_n_blk/LDB becomes 16 consistently).
7. 2658–2674: `M_tail/N_tail/K_tail` from final blocking; `LDB = bm_conf_utils.get_actual_LDB()` (line 2671) returns `wei_n_blk` when `use_buffer_b`; then `LDB` consistency check.
8. 2692: `init_aux_values` computes `M_chunks/N_chunks/K_chunks` (line 2921), `M_chunk_elems`, buffer sizes, `copy_B_wei_stride` (3067–3106, actual weights descriptor stride), `buffer_b_per_thread_sz` using final `LDB/wei_n_blk/N_blk/K_blk`, `LDB2` (2788 uses final `use_buffer_b`), cross-field stride checks.
9. 2785–2792: `LDB2` derived; 2801–2813: diagnostic reads final fields; return success.
10. Back in `brgemm_matmul.cpp` `pd_t::init` (after line 341/540): BRGEMM descriptors initialized with `bgmmc_.LDB` (cpp:441 etc.), postops/attrs/finalize; scratchpad registration via `init_scratchpad` (utils.cpp:3147+) books `key_brgemm_primitive_buffer_b = nthr * buffer_b_per_thread_sz` (3161) using final `use_buffer_b`.
11. Primitive `brgemm_matmul_t::init` (cpp:546+): `create_brgemm_matmul_copy_b` created iff final `use_buffer_b` (cpp:593–594); main/tail BRGEMM kernels created from descriptors with final LDB.
12. `execute_body`: `buf_B_ptr` bound from scratchpad iff `use_buffer_b` (cpp:1719–1742), pointers use `get_buf_B_ptr` (per-thread offset) vs direct `get_data_B_kn_ptr` based on the same flag; copy/chunk/BRGEMM loops use final blocking/tails.

Therefore no configuration uses a stale B-buffer assumption: every consumer (Buffer strategy, M/N/K blocking, batch address, LDB, B stride, copy kernel, scratchpad, JIT descriptors, tail kernels, execution addresses) sees the final flag; `M_chunks` is never read before `init_aux_values` (the predicate does not read it at all; diagnostic prints it only after full initialization). Integer safety: predicate uses only comparisons and no new multiplications; `LDB/wei_n_blk/tail/buffer` formulas unchanged from upstream and retain existing stride/overflow checks (`max_b_stride`, compressed addressing).

## F. B-buffer, LDB, Scratchpad and Kernel consistency analysis

- Mechanism changed: **adds** use of existing B copy path (copy kernel) for plain f32 AVX2 shapes in the predicate domain; does not change copy kernel, blocking heuristic, or JIT BRGEMM microkernel.
- For target `32x4096:4096x4104` P8 (`diag_formal_vs_baseline.txt`): baseline `use_buffer_b=0`, `LDB=4104`, scratchpad B booking 0, 0 copy calls, BRGEMM calls 260; formal `use_buffer_b=1`, `wei_n_blk=64`, `LDB=64`, `LDB2=65536`, `buf_b_per_thr=262144`, `buf_b_total=2097152` (2 MiB), `copy_b_calls=260`, `copy_rows=266240`, software copy bytes `68,157,440`, `copy_threads=8`, BRGEMM calls 260 unchanged. Same M_blk=32,N_blk=64,K_blk=1024,M_chunks=1,N_chunks=65,K_chunks=4. B pointers switch from direct plain B with row stride 16416 B to per-thread buffer panels with row stride 256 B; kernel gets `LDB=64` in descriptor and `brgemm_batch_element` pointers into buffer; same main/tail kernel selection and K accumulation order.
- `32x4096:4096x3072`: baseline LDB=3072/0 copy calls -> formal LDB=64, 192 calls, 50,331,648 B copied, scratchpad 2 MiB.
- `256x4096:4096x4104` (M_chunks=8, M_blk=32): formal copies 2080 calls / 545,259,520 B (8×B) and still measures 1.103x faster than baseline; this is why formal keeps prototype's no-M_chunks-restriction behavior after validation. Scratchpad remains 2 MiB (per execution/chunk reuse, not 545 MB).
- Pow2 `32x4096:4096x4096`: already `use_buffer_b=1` upstream; formal and baseline use identical config/copy bytes 67,108,864/LDB64; new policy not hit (`NO_NEW_POLICY_HIT`).
- Fallback `32x2048:2048x2056`: formal remains `use_buffer_b=0`, LDB=2056, 0 copy calls; unchanged.
- Existing SIMD-tail `32x2048:2048x2303`: baseline already copies (N%8!=0); formal no new-policy hit; copy path unchanged.
- Scratchpad capacity formula unchanged (`nthr * buffer_b_per_thread_sz`), booked only when final `use_buffer_b` true; no new buffers/global cache/thread sharing; copy kernel zero-pads N tail and copies exact K rows/tail; tail kernel unchanged.
- No public API/ABI change; no JIT kernel source change; only JIT descriptor LDB value changes as already occurs for existing pow2 copy cases.

## G. Final source diff statistics

- Files changed: 1 (`src/cpu/x64/matmul/brgemm_matmul_utils.cpp`), 62 insertions, 0 deletions (`git diff --check` clean; `git diff --stat`).
- No changes to other source files, headers, tests, scripts required for build, or build configuration.
- Added regression/perf tooling is outside core (`scripts/project05/run_m2_regression.ps1`, `run_m2_probes.ps1`, `run_m2_ab_bins.ps1`, `summarize_m2_ab.ps1`, `tools/project05/m2_probe/`), plus M0/M1/M2 docs/evidence in local checkpoint commits.

## H. Numerical correctness results

- **Formal benchdnn regression matrix** (`scripts/project05/run_m2_regression.ps1`, 36 cases × 6 configs = 216 runs, all pass and expected hit/fallback matched):
  - P8/1t/T2/T4/ALL24/default all `ALL PASS: 36 cases` (`run_regression_*.log`, `regression_m2_reg_*.csv`).
  - D1 targets (new policy hit confirmed by `ONEDNN_VERBOSE=dispatch` line): `32x4096:4096x3072/4104/4112/4160/6144`, `64/128/256x4096:4096x4104` all PASS + hit.
  - Excluded/fallback expected no-hit cases all PASS (see I).
- **Independent FP64 reference probe** (`m2_probe`, sampled full/boundary elements; error bound `4*K*u*sum_abs + 1e-30`, u=2^-24; no upstream tolerance change): 47 PASS lines in `summary_m2_probe.txt` covering all D1 targets, 15 boundary/fallback shapes, zeros (tol exact 0), small (1e-3), large (1e2) values; max observed tolerance ratio ≤ ~0.00025 (far below 1); weights/A unchanged (`inputs_unchanged=1`), repeated executions pass and are bit-identical (`repeat_bitwise=1`, `repeat_max_diff=0`), changing weights between executions with the same primitive passes (no stale copy reuse).
- **Bitwise determinism** benchdnn `--mode=B`: 4/4 passed incl. hit target `32x4096:4096x4104` (`benchdnn_bitwise_m2.log`).
- **gtests** Release/Debug: `test_matmul` 47 passed, 17 skipped (existing "Engine does not support this data type"), 0 failed both configs; `test_gemm_f32` 117 passed, 2 skipped (existing "CPU does not support non-zero offsets"), 0 failed both configs; `api-c` exit 0 Release/Debug; ctest `^(api-c|test_matmul)$` 2/2 passed. No upstream test/assert changed.
- **Multi-thread repeatable** independent probe across 1t/T2/T4/P8/ALL24/default: all PASS, bit-identical repeats, max errors identical across thread counts (`probe_threads_m2.log`).

## I. Threshold, tail, layout and special input tests

Boundary matrix (Release P8, actual configs from `regression_m2_reg.csv` / `config_validation_all.txt`; all pass reference):

| Case | Shape (M x K : K x N) | Actual new-policy hit | Notes |
|---|---|---:|---|
| M=1 | 1x2048:2048x4104 | false | GEMV fallback; PASS |
| M=2 | 2x2048:2048x4104 | true | M_blk=2,M_chunks=1,LDB=64; PASS |
| M=255 | 255x2048:2048x4104 | true | M_blk=32,M_chunks=8; PASS |
| M=256 | 256x2048:2048x4104 | true | M_blk=32,M_chunks=8; PASS |
| M=257 | 257x2048:2048x4104 | false | M>256 fallback; PASS |
| N=2296 | 32x2048:2048x2296 | false | N<2304 fallback; PASS |
| N=2303 | 32x2048:2048x2303 | false | N%8!=0, existing SIMD-tail copy path baseline; new policy false; PASS |
| N=2304 | 32x2048:2048x2304 | true | lower threshold, M_chunks=1; PASS |
| N=2305 | 32x2048:2048x2305 | false | N%8!=0 existing path; PASS |
| N=2312 | 32x2048:2048x2312 | true | N_tail=8; PASS |
| K=2047 | 32x2047:2047x2304 | false | K<2048 fallback; PASS |
| K=2048 | 32x2048:2048x2304 | true | lower threshold; PASS |
| K=2049 | 32x2049:2049x2304 | true | K_tail=1; PASS |
| pow2 N | 32x4096:4096x4096 | false | existing upstream copy path (not new policy); PASS |
| N=2056 | 32x2048:2048x2056 | false | below threshold/outlier fallback; PASS |
| M_chunks=1 | 32x2048:2048x2304 | true | actual M_chunks=1; PASS |
| M_chunks=2 | 128x2048:2048x2304 | true | actual M_blk=64,M_chunks=2; PASS |
| M_chunks=8 | 256x4096:4096x4104 | true | actual M_blk=32,M_chunks=8; PASS |
| M_chunks varies thread | 256x4096:4096x4104 | true | M_chunks=1 (1t/P8), 2 (T2), 4 (T4), 7 (ALL24/default) all PASS |

Layout/attribute/runtime cases (all `tests:1 passed:1`, new-policy hit false except padded plain weight):
- transposed weight `--wtag=ba` (32x2048:2048x2304): PASS, no new hit;
- prepacked weight `--wtag=any` (same shape): PASS, no new hit (kernel-native blocked B);
- bias `--bia-dt=f32 --bia_mask=2`: PASS, no new hit;
- post-ops `relu`, `sum:1`, `binary_add:f32:2`: PASS, no new hit;
- 3D batch `4x16x2048:4x2048x2304` with `abx` tags: PASS, no new hit;
- runtime dims `--runtime_dims_masks=1:0` / `0:2`: PASS via existing fallback implementation (`gemm:jit:f32`), no new hit;
- padded plain weight stride `--strides=:2336x1:`: PASS and new-policy hit; m2_probe strided A/B/C row padding (pad 16/32/64) all 3×3 PASS, inputs unchanged, new-policy hit in all parts;
- zero dimension `0x16:16x16`: benchdnn PASSED via `ref:any` (upstream path), no new hit/regression;
- non-zero submemory offset: `m2_probe offset` baseline and candidate produce identical failing outputs (part A/B/C same max_tol_ratio 242323/1753.79/52972.9); candidate new policy not hit because zero_offset guard; `test_gemm_f32` confirms upstream `CPU does not support non-zero offsets`; documented pre-existing upstream limitation, not introduced by M2.
- tails: N_tail 8/16/0 (4104/4112/4160/2312), N_tail=63 existing SIMD-tail (2303), K_tail=1/8 (2049/2056/2312), M_tail nonzero cases (255/257 fallback etc.) covered in probes/guard pages; all reference-pass.

## J. Multi-thread regression

- Thread runtimes tested: `1t` (OMP=1, mask 0x1), `T2` (2, 0x5), `T4` (4, 0x55), `P8` (8, 0x5555), `ALL24` (24, 0xFFFFFF), `default` (no OMP override, no affinity override; effectively 24 default). Every config passed all 36 regression cases with expected hit/fallback.
- Actual configuration printed by formal diagnostic across threads: `256x4096:4096x4104` M_blk/M_chunks = 256/1 (1t), 128/2 (T2), 64/4 (T4), 32/8 (P8), 37/7 (ALL24/default); `128x2048:2048x2304` M_blk/M_chunks = 128/1 (1t/T2/T4/P8) vs 64/2 (ALL24/default). Both hit policy consistently; no stale config; scratchpad per-thread derived from final nthr; no overlap observed.
- Independent FP64 probe at 1t/T2/T4/P8/ALL24/default: all PASS, `repeat_bitwise=1`, identical max error across thread counts; guard-page probe at P8 and ALL24 passed for `2x2049:2049x2312`.
- Concurrent executions/primitive contract: no shared/global state added; per-execution scratchpad; upstream primitive concurrency contract unchanged (not independently stress-tested beyond repeated/thread sweeps; M3 hardening item).

## K. Sanitizer and JIT memory access checks

- Debug build (`build/win-debug`) rebuilt with formal change; Debug `test_matmul` 47 passed/17 skipped/0 failed, Debug `test_gemm_f32` 117/2/0, Debug `api-c` exit 0, Debug benchdnn sample 5/5 PASS (including hit/tail shapes).
- Guard-page probe (`tools/project05/m2_probe guard`): `VirtualAlloc` with PAGE_NOACCESS guard page immediately after the exact last byte of plain B (`B_start = guard_page - K*N*4`), plus prefix canary for non-page-aligned sizes, weights-unchanged check, independent FP64 output check: 6 shapes all PASS, no access violation: `2x2048:2048x2304` (18,874,368 B), `2x2048:2048x2312` (N tail 8), `2x2049:2049x2304` (K tail 1), `2x2049:2049x2312` (both tails), `32x2048:2048x4104` (33,619,968 B), `32x4096:4096x4104` (67,239,936 B); prefix canary and weights unchanged in all. Guard-page probe cannot be passed by a JIT overread/write at B's end without faulting; JIT kernel itself is uninstrumented by ASan, so this is the primary JIT access-safety evidence.
- MSVC ASan build (`build/win-asan`, `/fsanitize=address`, Release, shared `dnnl.dll` + benchdnn; MSVC ASan dynamic runtime copied): 4-shape correctness sample `32x2048:2048x2304` (hit), `2x2049:2049x2312` (tails), `2x4096:4096x4104` (hit), `32x2048:2048x2056` (fallback) all PASSED with no ASan report (`benchdnn_asan_sample_m2.log`). Caveats: ASan build compile emitted only C5072 debug-info warnings and link warning LNK4044 ignored `/fsanitize=address` linker flag (compiler instrumentation active; runtime DLL copied); JIT/copy kernel machine code is not instrumented by ASan, so guard pages + address/config analysis remain necessary; Debug/ASan cover host configuration/scratchpad paths.
- Address/config proof: copy source reads limited to valid K rows and N columns via `load_bytes`/zero padding; destination bounded by per-thread scratchpad `nthr*buffer_b_per_thread_sz`; no new indexes/allocations; existing max_b_stride checks retained; per-thread buffer regions disjoint; no cross-thread sharing; no input modification (probes verify A/B unchanged). No confirmed memory safety defect found.

## L. Upstream test regression

Commands/results (logs in `docs/project05/evidence/m2/`):

| Test | Result | Notes |
|---|---|---|
| `api-c` Release / Debug | exit 0 / 0 | `gtest_api_c_release.log`, `gtest_api_c_debug.log` |
| `ctest -C Release -R "^(api-c|test_matmul)$"` | 2/2 passed | `ctest_basic_release_m2.log` |
| `test_matmul.exe --gtest_brief=1` Release / Debug | 47 passed, 17 skipped, 0 failed / same | skips all existing "Engine does not support this data type" (`test_matmul.cpp:97/346`), same counts as M0 |
| `test_gemm_f32.exe --gtest_brief=1` Release / Debug | 117 passed, 2 skipped, 0 failed / same | skips existing "CPU does not support non-zero offsets" (`test_gemm_common.hpp:606`), same as M0 |
| benchdnn smoke `--mode=C --dt=f32 --batch=inputs/matmul/test_matmul_smoke` | 250 tests: 131 passed, 113 skipped, 6 mistrusted, 0 unimplemented/invalid/failed | same counts as M0; `ref_int8:any 96`, `brg_matmul:avx2 23`, others; `benchdnn_smoke_m2.log` |
| benchdnn shapes_2d `ab/ab/ab` | 10/10 passed, 100% `brg_matmul:avx2` | `benchdnn_shapes_2d_m2.log` |
| benchdnn bitwise sample incl. target hit | 4/4 passed (`--mode=B`) | 7x13,128x128,1023x1025x769,32x4096x4104; `benchdnn_bitwise_m2.log` |
| Debug benchdnn sample | 5/5 passed | incl. 32x2048x2304 hit and 2x2049x2312 tails; `benchdnn_debug_sample_m2.log` |
| New M2 regression script | 36/36 × 6 thread configs passed | `run_regression_*.log`, `regression_m2_reg*.csv` |
| New M2 probe suite | 47 PASS (targets/bounds/modes/guards/strided); offset documented baseline=candidate pre-existing fail | `summary_m2_probe.txt`; thread probes 20 PASS (`probe_threads_m2.log`) |

No upstream test or assertion was modified; SKIP counts are historical existing skips, not counted as PASS.

## M. Target load performance (formal baseline vs candidate, paired interleaved)

Baseline = preserved clean `v3.14.2` benchdnn.exe + dll (`build/baseline-v3.14.2`, built from fixed commit before formal edit). Candidate = formal Release build (`build/win-release`). Same host/compiler/ISA/f32 `ab/ab/ab`/memory descriptors/data/warm-up/timing; `max-ms-per-prb=100`, 5 alternating base/candidate process pairs, P8 (`OMP=8`, mask 0x5555). `min_ms` = per-process benchdnn `%-time%`; speedup = paired median of per-pair base/cand min ratios. Raw logs `perf_m2_target_P8_*` / CSV `perf_m2_target_P8.csv`; summary `summary_m2_target_P8.txt`.

| Shape (M x K : K x N) | base med min ms (range) | cand med min ms (range) | paired speedup med (range) | base/cand GFLOPS | base/cand ctime ms |
|---|---:|---:|---:|---:|---:|
| 2x4096:4096x4104 | 1.2349 (1.2230-1.2966) | 1.1635 (1.1598-1.2131) | 1.065x (1.051-1.107) | 54.4 / 57.8 | 0.0151 / 0.0160 |
| 8x4096:4096x4104 | 1.4460 (1.3737-1.5909) | 1.4106 (1.3825-1.5357) | 1.025x (0.895-1.151) | 186.0 / 190.7 | 0.0077 / 0.0119 |
| 32x4096:4096x4104 | 2.7184 (2.3595-4.1695) | 2.3856 (2.3227-2.5299) | 1.108x (0.989-1.795) | 395.8 / 451.0 | 0.0082 / 0.0142 |
| 32x4096:4096x4112 | 2.7574 (2.2543-3.7517) | 2.1444 (2.0756-2.1979) | 1.328x (1.060-1.750) | 390.9 / 502.7 | 0.0084 / 0.0141 |
| 32x4096:4096x4160 | 3.2152 (2.6357-4.2503) | 2.0770 (2.0338-2.0986) | 1.532x (1.264-2.046) | 339.2 / 525.0 | 0.0086 / 0.0131 |
| 32x4096:4096x3072 | 3.8264 (3.7397-3.8970) | 1.3672 (1.3554-1.4153) | 2.820x (2.669-2.861) | 210.5 / 589.0 | 0.0084 / 0.0148 |
| 32x4096:4096x6144 | 11.6993 (10.3774-13.8826) | 3.2804 (3.2052-3.6196) | 3.575x (3.092-4.331) | 137.7 / 491.0 | 0.0093 / 0.0133 |
| 64x4096:4096x4104 | 5.0512 (4.2020-5.6721) | 3.7018 (3.6848-3.8395) | 1.353x (1.135-1.539) | 426.0 / 581.3 | 0.0079 / 0.0133 |
| 128x4096:4096x4104 | 8.2986 (7.4962-8.7092) | 6.5442 (6.2050-6.5857) | 1.296x (1.144-1.404) | 518.6 / 657.6 | 0.0088 / 0.0135 |
| 256x4096:4096x4104 | 15.4076 (14.8581-15.7849) | 13.7853 (13.4721-14.3740) | 1.103x (1.079-1.137) | 558.6 / 624.3 | 0.0087 / 0.0145 |
| 32x2048:2048x4104 | 0.8870 (0.8473-0.9243) | 0.7857 (0.7456-0.8369) | 1.124x (1.082-1.209) | 606.4 / 684.6 | 0.0094 / 0.0144 |
| 32x4096:4096x2304 | 1.4462 (1.4127-1.5793) | 0.9908 (0.9703-1.0433) | 1.448x (1.392-1.619) | 417.6 / 609.6 | 0.0085 / 0.0135 |

ALL24 target (5 pairs, `summary_m2_target_ALL24.txt`): all 5 medians improve; e.g., 32x4096x4104 1.508x, 4112 1.670x, 4160 1.875x, 3072 2.014x, 6144 2.970x, 64x4104 1.426x, 128x4104 1.471x, 256x4104 1.583x, 2048x4104 1.223x, 2304 1.205x, 8x4104 1.288x, 2x4104 1.057x (range 0.943-1.231 noisy baseline).

Cost breakdown: plain weights need no weight reorder/prepack (`wtag=ab` plain; weight prep time = 0); primitive creation includes copy-kernel JIT and increases by ~4–6 µs (candidate ctime 0.012–0.018 ms vs baseline 0.008–0.015 ms, i.e., +0.003–0.007 ms), negligible vs multi-ms steady-state execution; complete plain call cost = creation + steady-state execution, both reported. Direct-path baseline variance remains high (e.g., 32x4104 base range 2.36–4.17 ms vs candidate tight 2.32–2.53 ms), while paired median speedups and worst-pair values remain ≥0.99; no systematic target regression. Prepacked/other-impl not mixed into target metric.

## N. Independent validation and non-target path regressions

Predefined independent validation set (`scripts/project05/m2_shapes_validation.txt`, not used for threshold selection), 5 pairs P8/P8? results (`summary_m2_valid_P8.txt`, `summary_m2_valid_ALL24.txt`, `summary_m2_valid_1t.txt`):

- P8 medians: `16x2056:2056x2312` 1.064x, `7x4096:4096x3072` 2.437x, `33x2048:2048x4160` 1.341x, `24x2056:2056x4104` 1.083x, `12x8192:8192x2304` 1.561x, `48x2048:2048x6144` 2.197x, `255x2048:2048x4104` 1.123x, `256x2048:2048x2312` 1.184x, `20x2056:2056x2304` 1.325x. All hit new policy with expected configs (`config_validation_all.txt`), including K tails (2056/2057), N tails (2312), M=255/256.
- ALL24 medians: all improve (1.149x–2.760x) except `16x2056:2056x2312` 0.956x (range 0.915-0.983, ~4.4% slower under ALL24; same config N_blk=64/LDB=64; P8 gives 1.064x; recorded as a small repeatable thread-config-specific adverse sample for M3).
- 1t (3 pairs): all medians ≥1.038x, notable 7x3072 2.137x, 48x6144 2.375x, 24x4104 1.131x, 256x2312 1.232x; range includes noisy 0.878 on 20x2304 due baseline variance.
- Non-target plain regression set (`m2_shapes_nontarget.txt`, P8 3 pairs initial + 7-pair recheck `summary_m2_recheck_P8.txt`): initial 3-pair showed apparent 7% on `32x4096:4096x4096`; 7-pair interleaved recheck gave 1.019x (range 0.968–1.079) and controls `1000` 0.983x, `2056` 1.002x, `1536` 0.990x, `128x128` 1.000x, `257x513` 0.999x; full non-target summary `summary_m2_nontarget_P8.txt`: pow2 4096² 0.996x, 1024² 0.998x, 512² 0.974x (noise; range 0.964–1.034), 1000² 0.997x, 1023x1025 0.992x, small shapes 0.95–1.02x, large M 512x4096x4104 1.002x, 4096² 0.996x; no repeatable significant non-target regression.
- Layout/dtype/GEMV non-target paths 7-pair (`summary_paths_m2.txt`): transposed weight `wtag=ba` 1.035x (range 0.894–1.144), prepacked `wtag=any` 2304 1.002x, `any` 4104 1.016x, 3D batch 1.017x (0.917–1.605 noise), bf16 1.255x (path-identical noisy favorable), GEMV M=1 1.008x; all use same `brg_matmul:avx2` existing path with no new-policy hit; no regression trend. Path-identical variance up to ±10% on small ~0.3–2 ms measurements is noted and not interpreted as code effect.

## O. Performance mechanism evidence (fresh diagnostic build, F5)

Independent diagnostic build: `D:\_w05_m1_exp` refreshed with the exact formal predicate/call; M1 counters enabled via `ONEDNN_M1_DIAG=1`; baseline diagnostic DLL preserved in `build/tools/m1-probe-exp-baseline/`. Fresh log `diag_formal_vs_baseline.txt` (13 shapes):

| Shape | use_buffer_b base→formal | LDB base→formal | scratchpad B base→formal | copy calls / software bytes base→formal | BRGEMM calls | blocking params |
|---|---|---:|---:|---:|---:|---|
| 32x4096:4096x4104 | 0→1 | 4104→64 | 0→2,097,152 B (256 KiB/thr ×8) | 0→260 / 68,157,440 B | 260→260 | M_blk=32,N_blk=64,K_blk=1024,M_chunks=1 unchanged |
| 32x4096:4096x3072 | 0→1 | 3072→64 | 0→2,097,152 B | 0→192 / 50,331,648 B | 192→192 | unchanged |
| 32x4096:4096x4160 | 0→1 | 4160→64 | 0→2,097,152 B | 0→260 / 68,157,440 B | 260→260 | unchanged |
| 128x4096:4096x4104 | 0→1 | 4104→64 | 0→2,097,152 B | 0→260 / 68,157,440 B | 260→260 | M_blk=128,M_chunks=1 unchanged |
| 256x4096:4096x4104 | 0→1 | 4104→64 | 0→2,097,152 B | 0→2080 / 545,259,520 B (8×B) | 2080→2080 | M_blk=32,M_chunks=8 unchanged |
| 32x2048:2048x4104 | 0→1 | 4104→64 | 0→2,097,152 B | 0→130 / 34,078,720 B | 130→130 | unchanged |
| 32x4096:4096x2304 | 0→1 | 2304→64 | 0→2,097,152 B | 0→144 / 37,748,736 B | 144→144 | unchanged |
| 7x4096:4096x3072 | 0→1 | 3072→64 | 0→2,097,152 B | 0→192 / 50,331,648 B | 192→192 | unchanged |
| 16x2056:2056x2312 | 0→1 | 2312→64 | 0→2,097,152 B | 0→111 / 19,474,432 B | 111→111 | N_tail=8,K_tail=8 unchanged |
| 32x2048:2048x2056 (fallback) | 0→0 | 2056→2056 | 0→0 | 0→0 | 66→66 | unchanged |
| 32x4096:4096x4096 (pow2 existing) | 1→1 | 64→64 | 2,097,152→2,097,152 | 256/67,108,864→same | same | no new policy hit |
| 32x2048:2048x2303 (existing SIMD tail) | 1→1 | 64→64 | 2,097,152→same | 72/18,874,368→same | same | no new policy hit |

- Confirmed: new policy only changes copy-B strategy (0→1), LDB (N→64), scratchpad B booking (0→2 MiB at 8 threads), copy call/byte counts; blocking parameters and BRGEMM call counts/path unchanged; main/tail kernels same family; Python-style software counts are kernel counts, not DRAM/cache hardware traffic (no PMU available; no IPC/cache-miss/bandwidth numbers fabricated).
- Mechanism: direct plain B traversal with row stride `N*4` (e.g., 16,416 B for N=4104) has severe strided-access cost; compact per-thread copy into `[K_blk x 64]` panels makes BRGEMM B loads stride 256 B contiguous panels and zero-pads N tails; copy cost is amortized across M rows and K/N blocks, giving 1.1–3.6x gains without changing blocking/JIT kernels. Software copy bytes explain overhead, not DRAM traffic; cache cold/warm M1 evidence showed direct path still slower cold, so gain is not a warm-cache artifact.
- M_chunks>1 evidence (`summary_mchunks_proto.txt`, formal condition): copy still wins on 128x2304 (M_chunks2), 64x2304, 256x2048x2304, 128x2312, 255x4104 (M_chunks8), 256x4104 (M_chunks8), 256x3072 (3.27x), justifying no `M_chunks==1` restriction and matching prototype behavior.

## P. Known defects, limitations, risks

- Thresholds `M<=256`, `N>=2304`, `K>=2048` are empirical on i7-14650HX AVX2; not claimed optimal for all AVX2 CPUs. Source comment and design document state this; M3/M4 should validate on additional AVX2 hardware if available or replace with robust cost model.
- `M_chunks>1` shapes enable repeated copies (e.g., M=256,N=4104 copies 8×B = 545 MB software bytes); measured positive across tested shapes (1.10–3.27x), but large-M_blk splitting depends on heuristic/thread count; M>256 excluded. Potential regression risk on untested shapes/thread counts; M3 should include more M_chunks/config grid.
- Independent validation `16x2056:2056x2312` under ALL24 measured 0.956x (range 0.915–0.983), while P8 1.064x; small repeatable thread-config-specific adverse sample; M3 to investigate whether copy threshold or thread-dependent copy overhead warrants refinement (e.g., cost guard), without silently dropping samples.
- Target baseline direct path has high process/address/stride variance; one pair for 32x4104 gave 0.989x ratio due fast baseline; median 1.108x and paired range 0.989–1.795; more extensive M4 audit needed; do not claim per-pair worst-case speedup.
- Primitive creation increases ~4–6 µs (extra copy-kernel JIT) on hit shapes; full-call cost negligible for target sizes but relevant to tiny-shape domains (not hit by policy).
- Non-zero offset descriptors: pre-existing upstream brgemm matmul limitation (gtest skip + probe baseline/candidate identical wrong outputs); policy guarded by `offset0()==0`; not fixed in M2 (out of scope). Padded plain row strides are supported/hit and verified.
- ASan build: compile instrumentation succeeded, sample pass, but linker emitted LNK4044 warning for `/fsanitize=address` (runtime DLL copied) and JIT-generated code is not instrumented by ASan; guard-page probes + Debug + address analysis provide JIT safety evidence. No PMU/perf counters; Windows-only MSVC environment; no Linux/GCC/Clang/sanitizer validation.
- Upstream overlap risk: #6671/#6717/#6718 covers AVX-512 only, M 64..1024; this AVX2 small-M/non-pow2 policy is distinct and currently absent on upstream main `93ab4fc`; monitor upstream before/after M3; no upstream tests modified.
- Unverified under new policy: bias/post-ops/scales/ZP/runtime/transposed/prepacked/batch are excluded by predicate and verified to use original path (not hit); if future expansion is desired, must explicitly test. Input with non-unit inner stride/custom weird layouts not matched by plain tags falls back.
- Formal branch now has core change and local commits; **nothing pushed to origin; no Release tag created**; `.idea/` remains untracked pre-existing workspace metadata.

## Q. Local commit SHA

- Formal source commit (`cpu: x64: refine AVX2 f32 matmul B-buffer policy for small-M shapes`): `b0a357a25dddba1986ab241477d6f8293cd1a7f3`.
- Project materials/evidence checkpoint commit: `a176e2db99` (M0/M1/M2 docs, evidence, scripts, tools); a subsequent local docs commit records this SHA. Both are local-only on `project05/main`; no push/pull/upstream modification.

## R. M3 follow-up verification list

1. Additional boundary/correctness hardening matrix: all attrs (bias/post-ops/scales/ZP), runtime dims, prepacked/transposed, padded strides/offsets rejection contracts, tails across M/N/K, M_chunks grids across thread counts; bitwise/reference repeatability; concurrent primitive execution according to upstream contract.
2. Cross-hardware validation if available: non-hybrid/other AVX2 CPUs, different thread runtimes (TBB/threadpool), Linux/GCC/Clang/sanitizers (ASan/UBSan/TSAN where applicable); recalibrate thresholds or add cost model using cache/runtime info without machine-name hardcode.
3. Investigate ALL24 `16x2056:2056x2312` ~4.4% regression and any M_chunks/copy-overhead interplay; consider guard/cost refinement only with reproducible evidence and no benchmark-specific shape lists.
4. Extended performance audit (M4): more independent processes/paired runs, full target+validation+non-target matrices across P8/ALL24/1t/T-series, primitive creation/reuse costs, cold/warm cache states, final release performance report; re-check upstream #6671/#6717/#6718 family for AVX2 extension.
5. Keep guard-page/ASan/Debug checks in regression; consider adding a persistent minimal regression test input/file listing target/tail/fallback cases (already added M2 scripts; upstream test files untouched).
6. Review whether verbose `create_dispatch` diagnostic line is acceptable upstream style; retain or convert to existing debuginfo if upstream feedback requires; ensure no experimental env/instrumentation ever enters formal branch.

## S. Final conclusion

M2 implemented the selected AVX2 f32 plain-weight B-buffer policy in one core file with a small, clearly guarded change after the blocking heuristic, preserving every fallback path and all upstream APIs/tests. Formal diagnostics confirm the new path actually hits (`avx2_f32_plain_b_copy:enabled`), switches copy-B/LDB/scratchpad consistently with unchanged blocking and BRGEMM execution, and falls back cleanly on pow2, tail, threshold, layout, attribute, batch, runtime, and offset-excluded inputs. Independent FP64 reference probes, benchdnn reference matrix across six thread configurations, Debug/ASan checks, guard-page JIT boundary probes, gtests, ctest and benchdnn smoke/shapes/bitwise regressions all pass without modifying upstream tests. Formal paired performance supports the M1 hypothesis: P8 target median speedups 1.07–3.58x (e.g., 32x4096x4104 1.108x, 4112 1.328x, 4160 1.532x, 3072 2.820x, 6144 3.575x, 64/128/256x4104 1.353/1.296/1.103x), independent validation shapes up to 2.76x, and non-target paths remain statistically unchanged; one small ALL24 validation regression (0.956x on 16x2056x2312) and empirical-threshold/ASan-JIT caveats are recorded for M3.

**M2 gate: PASS — READY FOR M3 CORRECTNESS HARDENING.** Stop after M2; await M3 authorization. No push, no release tag.
