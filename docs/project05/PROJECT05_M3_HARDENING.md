# PROJECT 05 — M3 CORRECTNESS HARDENING REPORT

**AVX2 FP32 BRGEMM MatMul - Numerical Correctness - JIT Memory Safety - Policy Boundary Verification**

Date: 2026-12-17
Project: PROJECT 05 (laowu), workspace `D:\oneDNN-CPU-Performance-Engineering`
Branch: `project05/main`
Fixed upstream: oneDNN `v3.14.2`, commit `4db284662a37cf46401655b5ee99391d9de52c00`
M2 formal source commit: `b0a357a25dddba1986ab241477d6f8293cd1a7f3`
M3 scope: independent verification/hardening only; **no change to oneDNN core source was needed or made**.

### Mechanism statement (authoritative wording for M3)

The implemented optimization is: **within the verified AVX2 FP32 Plain-Weight MatMul applicability domain, actively enable the existing B-copy/B-buffer compute path, improving BRGEMM execution efficiency through a compact weight layout.** It is not a reduction of B-copy, not elimination of weight packing, not a new SIMD microkernel, not a JIT rewrite and not a blocking-heuristic redesign. It may increase B-copy call count, software data-copy volume, per-thread scratchpad usage and primitive-creation JIT cost; these costs are evaluated together with execution benefit. Historical research hypotheses and raw experiment records (M1/M2 evidence) are preserved; where a historical note stated an opposite mechanism or an `M_chunks == 1` implementation guard, this report and the corrected PERFORMANCE.md wording take precedence (see section L).

---

## A. Repository and baseline

- Actual working branch/HEAD at M3 start: `project05/main` at `ee3452cff9afcde50936f6df38d453f217163e57` (M2 final record commit); parent `b0a357a25dddba1986ab241477d6f8293cd1a7f3` is the M2 formal source commit; fixed upstream tag `v3.14.2` = `4db284662a37cf46401655b5ee99391d9de52c00`.
- Remotes: `upstream` = `https://github.com/uxlfoundation/oneDNN.git` (untouched); `origin` = `git@github.com:wangwangscodeheart/oneDNN-CPU-Performance-Engineering.git` (no push in M3, no Release tag). Upstream history preserved.
- Working tree at M3 start: only pre-existing untracked `.idea/`; builds ignored. M2 formal source diff verified directly with `git show b0a357a25d -- src/cpu/x64/matmul/brgemm_matmul_utils.cpp`: one file, +62/-0 lines (helper, call-site flip, verbose diagnostic, comment, include).
- After M3 test/evidence work: `git diff b0a357a25d -- src` is empty; core source is bit-identical to the M2 formal source commit. M3 adds only tools/scripts/evidence/docs.
- Preserved binaries used:
  - clean `v3.14.2` baseline: `build/baseline-v3.14.2/benchdnn.exe` + `dnnl.dll`;
  - formal Release: `build/win-release/...`; formal Debug: `build/win-debug/...`;
  - MSVC ASan build: `build/win-asan/...` (shared `dnnl.dll`, `benchdnn.exe`);
  - independent M1 diagnostic worktree `D:\_w05_m1_exp` (used only for software copy-counter confirmation; not part of formal source).
- Host/toolchain unchanged from M0/M2: i7-14650HX (8 P-cores with SMT, logical 0..15; 8 E-cores, logical 16..23), effective ISA `avx2_vnni`, no AVX-512/AMX; Windows 11, MSVC 19.44.35228, CMake 4.4.2, OpenMP vcomp 2.0; no PMU/perf, no Linux distro, no GCC/Clang/usable Python. All timing is wall-clock benchdnn `--mode=P`; no PMU counters were fabricated.

## B. M2 formal source independent review

Reviewed `src/cpu/x64/matmul/brgemm_matmul_utils.cpp`, `brgemm_matmul_utils.hpp`, `brgemm_matmul.cpp`, `brgemm_matmul_copy_utils.cpp`, `cpu_matmul_list.cpp`, and the actual stream of `use_buffer_b` consumers. Key line references below are current-file line numbers (equal to M2 formal commit).

| # | Review item | Finding |
|---|---|---|
| 1 | Helper predicates | `should_enable_avx2_f32_plain_b_copy()` (utils.cpp:1692-1720) requires: `bm_conf_utils.is_f32()`, `isa == avx2`, `ndims == 2`, `batch == 1`, static (not runtime M/N/K), not GEMV, explicit src/wei/dst/acc = f32, plain src/wei/dst tags, not blocked/transposed/`treat_A_as_plain`, default attributes (no bias/reduce/sum/eltwise/binary/src/wei/dst scales/decompression/packed sparse/s8s8 compensation/any zero point), `1 < M <= 256`, `N >= 2304`, `K >= 2048`, `N % 8 == 0`, `!is_pow2(N)`. Zero submemory offset is checked at the call site (`offset0()==0` for A/B/C, utils.cpp:2622-2623). No new arithmetic susceptible to signed overflow (thresholds compare `dim_t` before `%8`; no size multiplication in helper), no allocation/noexcept assumption, no global state. |
| 2 | Call-site order | Original `use_buffer_b = bm_conf_utils.use_buffer_b()` at utils.cpp:2440. Call site at 2622-2629 runs **after** `compute_blocking_heuristic()` (2619) and **before** `wei_n_blk` adjustment (2636), `LDB` derivation (2671), `init_aux_values` (2692), `max_b_stride` check (2712-2723), diagnostic (2801-2813) and return (2815). Local `avx2_f32_plain_b_copy_enabled` is set only when the original flag was false, so no stale cached value exists. |
| 3 | All `use_buffer_b` reads/writes | Writes: original assignment utils.cpp:2440, AVX2-flip utils.cpp:2627; the only other write (utils.cpp:1260) is inside `compute_blocking_heuristic_avx512()` and unreachable on the AVX2 f32 path (dispatch at utils.cpp:1930-1933). Reads: hpp `use_buffer_b()` method (hpp:372-407), `get_actual_LDB()` (hpp:409-417), copy-kernel creation (cpp:593), execution trigger (cpp:797-800), buffer pointers/offset selection (cpp:1740,1766,2195-2196,2244-2255,2261-2270,2418), scratchpad booking (utils.cpp:3160-3162). No consumer between 2440 and 2625 latches the flag for the AVX2 path; all downstream consumers see the final value. |
| 4 | Blocking consistency | AVX2 heuristic `compute_blocking_heuristic_avx2_f32()` (dispatch 1933) does not read `use_buffer_b`; it reads `use_buffer_a` only. `M_blk`, `M_chunks`, `N_blk`, `N_chunks`, `K_blk`, `wei_n_blk` are unchanged by the flip; `check_n_blk_fixed()` is true for explicit plain weights, so `N_blk` stays 64 and the `wei_n_blk > N_blk` adjustment at 2636 is not triggered in this domain. Config matrix and M1-M2 diagnostics confirm identical blocking baseline vs candidate. |
| 5 | LDB/LDB2 derivation | `LDB` comes from `get_actual_LDB()` (hpp:409-417): when `use_buffer_b` is true it returns `wei_n_blk` (64 for this domain) instead of `B_strides[1]/b_dt_sz` (padded/plain row stride). `LDB2` is computed after the flip at utils.cpp:2785+ using final `LDB`; for AVX2 f32 it is not consumed by the AMX-only brgemm attribute, but remains internally consistent. |
| 6 | B-stride vs real memory descriptor | `copy_B_wei_stride` for plain B is `wei_d.strides()[ndims-2] * b_dt_sz` (utils.cpp:3098), i.e. padded row stride bytes for non-canonical plain strides; `B_strides` are derived from the actual weights descriptor earlier (utils.cpp:2582). The existing `max_b_stride` check uses `copy_B_wei_stride` when `use_buffer_b` (utils.cpp:2712-2723). Padded plain A/B/C descriptors, tails and `--strides` cases passed FP64 + guard tests (sections E-G). |
| 7 | Scratchpad size and per-thread offsets | `buffer_b_per_thread_sz = 4 * rnd_up(N_blk, LDB) * rnd_up(K_blk, wei_k_blk) * brgemm_batch_size * K_chunk_size` (utils.cpp:3007-3018) = 262,144 B/thread in this domain (`K_blk=1024, LDB=N_blk=64, batch_size=1, K_chunk_size=1`). Booked `nthr * buffer_b_per_thread_sz` (utils.cpp:3161). `get_buf_B_ptr()` uses `ithr * buffer_b_per_thread_sz + ...` (cpp:2244-2255); execution `ithr < num_threads_used <= nthr_ = min(current_threads, bgmmc.nthr) <= booked nthr`. Registry adds 128 B alignment capacity per booking; measured total = `nthr * 262,784 + 256` (263,040 B at 1t; 2,102,528 B at 8; 6,307,072 B at 24), matching observations. |
| 8 | Copy-kernel creation conditions | Copy kernel is created iff `use_buffer_b && !packed_sparse_weights` (cpp:593); for plain f32 AVX2 it uses the existing `jit_brgemm_matmul_copy_b_f32_t<Ymm>` path. Copy kernel zero-pads N columns beyond `current_N_blk` without loading source (`n - ncolumns <= 0` branch, copy_utils.cpp:4771-4775) and copies `current_K_iters` rows. No new kernel added. |
| 9 | BRGEMM descriptor creation | BRGEMM descriptors use final `LDB` (64), final `vM/vN/vK` tail sizes and existing `init_aux_values` results. Blocking and BRGEMM call counts are unchanged; only B pointer (compact buffer) and B stride change. |
| 10 | Actual execution address selection | A/B/C addresses: A/C unchanged from `get_data_*_ptr`; B source for copy uses `get_data_B_kn_ptr()` (padded/real strides); B compute pointer uses `get_buf_B_ptr()` compact per-thread buffer (cpp:2195-2196). Copy trigger is at `mb == m_start && !skip_copy_b` inside the `(mc,nc,mc)` work item (cpp:797-800); `kc_prev` resets each work item (cpp:766), so B is copied once per (M chunk, N block, K block) and reused across M blocks in the same chunk depending on `M_chunk_size`. |
| 11 | N/K tails | `current_N_blk = get_N_kernel_size(n_blk_idx)` (cpp:1575); N tail is stored with zero padding to `wei_n_blk=64`; K tail uses `current_K_iters = K % K_blk` via existing `is_K_tail` path (cpp:1551-1554,1593-1615). Guard-page and FP64 tests covered N=2312 (tail 8), K=2049/2056/2057 tails, both tails, and M tails (255/256) with M_chunks>1. |
| 12 | Verbose diagnostic ambiguity | `verbose_printf("cpu,matmul,avx2_f32_plain_b_copy:enabled,...")` at utils.cpp:2801-2813 is emitted only when local `avx2_f32_plain_b_copy_enabled` is true, which requires original `bgmmc.use_buffer_b == false` (call site 2625-2628). A workload that already used B-buffer (pow2 N>=128 or N%8!=0 SIMD tail) does **not** print the line. Therefore the diagnostic distinguishes: predicate true (not printed if original already true), original buffer true (no line; verified pow2 control), and actual false->true flip (line printed). No ambiguity fix was needed. |
| 13 | Non-target path preservation | Predicate false for all excluded dtypes/layouts/attributes/batch/runtime/offset/tail/pow2/threshold shapes; M2/M3 benchdnn parity and 216-case regression confirm original implementation selection and outcomes. Existing pow2/tail copy paths remain active unchanged (control `32x4096:4096x4096`: no new line, baseline/candidate scratchpad both 2,102,528 B). |

No uninitialized-member access, stale configuration, wrong derived parameter, signed integer overflow, problematic `size_t` conversion, capacity error or invalid `noexcept` assumption was found. **No P0/P1/P2 correctness, memory-safety, configuration or diagnostic defect was found in the M2 core change.** (Performance-domain residual is treated separately in sections J/K/L.)

## C. Actual new-policy hit vs original B-buffer path

Predicate boundary matrix (`scripts/project05/run_m3_correctness.ps1`; all independent FP64 checks PASS, all hits matched expected):
- M boundary (`K=2048,N=4104`): M=1 -> false (GEMV), M=2/31/32/33/255/256 -> true, M=257 -> false; all PASS.
- N boundary (`M=32,K=2048`): N=2296 -> false; 2303 -> false (N%8!=0, existing tail path); 2304 -> true; 2305 -> false; 2312 -> true; 2360/2368 -> true; 2048/4096/8192 -> false (pow2, original B-buffer path where N>=128; no new line); N=12288 (non-pow2 large legal) -> true; N=16384 (pow2) -> false; all PASS.
- K boundary (`M=32,N=2304`): K=2047 -> false; 2048/2049/3071/3072/3073 -> true; K=8192 -> true; K tails 2056/2057 and both-tail 2x2049x2312 -> true; all PASS.
- Descriptor/attr matrix (36 benchdnn cases, section F): hit/fallback exact; candidate vs clean baseline status and implementation summary identical for every case.
- Hit distinction verified: config matrix rows with hit=true show `LDB=64, wei_n_blk=64, use_buffer_b=1` and new scratchpad B bytes; hit=false controls preserve baseline scratchpad and blocking. Pow2 control `32x4096:4096x4096` has hit=false while scratchpad remains 2,102,528 B (original path), confirming it is not misclassified as a new-policy win.

Mechanism/diagnostic counters confirmed with independent M1 worktree (`diag_copy_counters.txt`): copy calls / software bytes match the model exactly for 16x2056x2312 ALL24 (111 / 19,474,432 B), 8x4096x4104 P8 (260 / 68,157,440 B), 256x4096x4104 P8/ALL24 (2080/545,259,520 B and 1820/477,102,080 B), 2x2048x2304 P8 (72 / 18,874,368 B), 2x4096x4104 P8 (260 / 68,157,440 B). Model: `copy_calls = M_chunks * N_chunks * K_chunks`, `copy_bytes = M_chunks * N_chunks * K * wei_n_blk * 4`; `LDB` changes from real row stride to 64; blocking/BRGEMM call count unchanged.

## D. M_chunks > 1 extended applicability verification

- Source facts: AVX2 heuristic passes `M_chunk_size=1` (`reset_blocking_state`/blocking params), so `M_chunk_elems = M_blk`; `M_chunks = div_up(M, M_blk)` and `num_M_blocks = div_up(M, M_blk)` in `init_aux_values()` (utils.cpp:2917-2929). `M_chunk_tail = num_M_blocks % M_chunk_size = 0`; last-block partial rows handled by existing `M_tail = M % M_blk` (`M_chunk_tail_elements`). The helper does not read or depend on `M_chunks` (computed later); no premature dependency.
- Parallel work/ownership: `parallel_work_amount = batch * M_chunks * N_chunks` (cpp:1990); each work item `(mc,nc,b)` is balanced across threads. B copy happens once per `(mc, nc, kb)` on the first `mb` of that M chunk (`mb == m_start`, cpp:759-800); each thread owns its disjoint `buffer_b_per_thread_sz` region via `ithr` (cpp:2249); no thread shares or overwrites another thread's B buffer. Repeated B copies across M chunks are real and expected (see G3 copy counts/bytes); scratchpad size does not grow with M_chunks (per-thread size is fixed; total grows only with `nthr`).
- Configuration contract across thread counts (`correctness_config.csv`, 35 rows): for `256x4096:4096x4104`, actual `M_blk/M_chunks` = 1t `256/1`, T2 `128/2`, T4 `64/4`, P8 `32/8`, ALL24 `37/7`; `LDB=64`, `N_blk=64`, `K_blk=1024`, `N_chunks=65`, `K_chunks=4` in all; scratchpad 263,040 / 525,824 / 1,051,392 / 2,102,528 / 6,307,072 B. Additional splits: 192x2048x4104 ALL24 `M_blk=64, M_chunks=3`; 255x2048x4104 P8 `32/8`, ALL24 `37/7`; 256x2048x2304 P8/ALL24 `128/2`; 128x2048x2304 ALL24 `64/2`. M_chunks=1,2,3,4,7,8 all actually produced.
- Correctness verified for every representative M_chunks: independent FP64 reference (mode 0, including repeat bitwise and weight-change) PASS on 256x4096x4104 at 1t/T2/T4/P8/ALL24 (M_chunks 1,2,4,8,7), 192x2048x4104 ALL24 (M_chunks 3), 255x2048x4104 P8/ALL24 (8/7), plus 59-case boundary probe and 216-case benchdnn regression. Guard/tail tests at 255x2049x2312 (M_chunks 8 P8, M_chunks 7 ALL24, 1t) all PASS; user-scratchpad guard and concurrency tests include M_chunks>1 shapes. Same-PD sweep (`correctness_threads.csv`): one PD created at 24 threads (`M_chunks=7`, scratchpad 6,307,072 B) executed at 1/2/4/8/24 threads all PASS; one created at 8 threads (`M_chunks=8`, 2,102,528 B) executed at 1/2/4/8/24 (threads used capped at 8) all PASS; tail shape 255x2049x2312 1/8 PASS.
- Performance (`summary_perf_G3.txt`, 7 pairs for core sweep): 256x4096x4104 copies and speedups: 1t M_chunks1 copies 260 / 68.16 MB, 1.210x; T2 M_chunks2 520 / 136.31 MB, 1.188x; T4 M_chunks4 1040 / 272.63 MB, 1.152x; P8 M_chunks8 2080 / 545.26 MB, 1.139x; ALL24 M_chunks7 1820 / 477.10 MB, 1.619x. K/N variants (5 pairs): 256x2048x4104 1.060x P8 / 1.368x ALL24; 256x4096x3072 3.196x / 2.187x; 256x4096x6144 4.072x / 3.045x; 256x8192x2312 1.201x / 1.118x (medians; see raw ranges/outliers).
- Decision: **M_chunks > 1 extension is verified correct and beneficial; do not restore the M1 design-summary `M_chunks==1` restriction.** No M_chunks-specific cost constraint was added because no severe repeated-copy regression or resource anomaly was observed (G3 all medians positive; copy volume matches expected scaling; scratchpad bounded by threads).

## E. Numerical correctness matrix

- Independent reference: FP64 accumulation over sampled output elements (`M*N <= 8192` -> all elements; otherwise deterministic row/column mesh including edge/tail rows/cols; mode 11 checks all M*N elements). Error definitions: `abs_err = |C_f32 - ref_f64|`, relative definition uses `abs_err/|ref|` if `|ref| > 1e-30`, `max_tol_ratio = max(abs_err/tol)`. Tolerance (`u = 2^-24`): `tol = 4 * K * u * sum_k |A_ik * B_kj| + abs_floor`; normal modes use `abs_floor = 1e-30`; subnormal/non-finite modes 9-11 use `abs_floor = 4 * K * denorm_min` (`1.14794e-41` at K=2048; `1.1485e-41` at K=2049) so subnormal behavior is not masked. No upstream benchdnn tolerance was loosened.
- `correctness_modes.csv` (modes 4..11 x 3 shapes: 8x2048x2312, 2x2049x2304, 32x2048x2304; all PASS, inputs_unchanged=1 for all):
  - mode 4 identity: max_abs=0, max_rel=0, max_tol_ratio=0 (exact).
  - mode 5 all positive: max_abs 6.16e-4..8.91e-4, max_tol_ratio 0.00203..0.00299.
  - mode 6 all negative: max_abs 7.44e-4..7.53e-4, max_tol_ratio 0.00244..0.00247.
  - mode 7 mixed signs: max_abs ~4.1e-7, max_tol_ratio ~7.34e-6..7.40e-6.
  - mode 8 strong cancellation: max_abs 3.33e-5, max_rel up to 5.91e-2 on near-zero cells (abs error bound is tol-ratio based), max_tol_ratio 2.95e-5.
  - mode 9 subnormal A inputs * normal B: max_abs 7.68e-42..7.75e-42, max_tol_ratio ~6.97e-6..7.02e-6; DAZ/FTZ flushing of A would fail the strict tolerance.
  - mode 10 normal inputs crossing subnormal product/accumulation: max_abs 6.13e-43..6.19e-43, max_tol_ratio 0.00578..0.00584.
  - mode 11 NaN/+Inf/-Inf/zero/subnormal/large rows with positive B: all rows present per M (pattern `i%8`) and all M*N outputs checked; nonfinite outputs checked (6,936 on 8x2048x2312; 2,304 on 2x2049x2304; 27,648 on 32x2048x2304); all NaN positions NaN, +Inf positions +Inf, -Inf positions -Inf, finite rows within tolerance; max_abs 2.25e10 only for the 1e17-magnitude finite row, max_rel 3.86e-4, max_tol_ratio <=0.00769.
- Baseline parity: probe modes 9/10/11 on 8x2048x2312 run with baseline DLL give PASS with identical metrics (`max_abs 7.67912e-42/6.1921e-43/2.25265e10`, `max_tol_ratio 6.96972e-6/0.00584238/0.00768762`) to candidate; candidate arithmetic output is unchanged by B copy.
- Repeated execution and weight change: mode 0 across 30 boundary/large shapes and 216 benchdnn regression cases: repeat_bitwise=1, repeat_max_diff=0, weight_change_pass=1, inputs_unchanged=1. Zero-input and identity cases exact.
- MXCSR recorded during modes: `0x1fa0` normal, `0x1fb2` after subnormal tests (sticky exception flags differ; FTZ bit 15 / DAZ bit 6 are 0 in both, control mask `0x8040` not set). oneDNN makes no stronger guarantee if a user changes FTZ/DAZ; tests document default environment behavior only.
- Large legal shapes: 2x2048x12288 (non-pow2 hit) and 2x8192x2304 (hit) PASS; N=16384 pow2 excluded PASS; large tails/block boundaries K=2047/2048/2049/3071/3072/3073, N=2296/2303/2304/2305/2312/2360/2368 PASS. Capacity/scratchpad stays `nthr*262,784+256`; no capacity anomaly.

## F. Memory Descriptor and Attribute boundaries

`correctness_benchdnn.csv` (36 cases; candidate vs clean v3.14.2 baseline status counts and implementation summary identical in all cases; hit matches expectation; no FAIL):
- Plain `ab/ab/ab` hit only with expected new line; PASS.
- Padded plain strides: explicit strides for A only/B only/C only/all (`--strides=...` with all three explicit; padded A/C with `wtag=ab` works) -> **hit=true, PASS**; padded A with weights `any` resolves B to blocked -> hit=false, PASS (fallback preserved).
- Transposed weight `wtag=ba` -> no hit PASS; prepacked `wtag=any` -> no hit PASS; explicit blocked `wtag=BA16a64b` -> no hit PASS; transposed A `stag=ba` -> no hit PASS; `stag=any,dtag=any` resolve to plain A/C -> hit=true PASS; transposed C `dtag=ba` -> upstream SKIP, same baseline.
- Batched 3D `4x16x2048:4x2048x2304`, batch=1 3D `1x2x2048:1x2048x2304`, broadcast `1x2x2048:4x2048x2304` -> no hit PASS; runtime M/N (`--runtime_dims_masks=1:0`, `0:2`) -> no hit PASS (original fallback implementation).
- Sparse: CSR weights f32 -> no hit PASS (same impl baseline); packed sparse `u8:s8:s32` -> upstream SKIP same baseline; `packed_sparse_weights` also excluded in predicate.
- Attributes: bias mask2, post-op relu/linear/sum/binary_add/prelu, scales src/wei/wei-per-oc/dst/all -> all **no hit PASS**; weight decompression (f32:s8:f32 with fpmath strict:true) -> no hit PASS; zero points src/wei on f32 -> upstream unimplemented/failed rejection same baseline (policy not involved; predicate excludes ZP); dropout -> upstream SKIP same baseline; precomputed reductions -> public MatMul API cannot set reduce desc (internal only; predicate excludes `with_reduce`); pd init default-attr check rejects non-default unlisted attrs.
- Legal attributes that do not affect AVX2 f32 kernel/B-buffer config: `--attr-fpmath=bf16` (bf32 path is gated on `avx512_core_amx`, `bf32_dt` constructor utils.cpp:353) and `--attr-acc-mode=relaxed` (only consumed by AMX heuristic, utils.cpp:1829) remain eligible (hit=true) and PASS with baseline parity; verified they do not alter AVX2 f32 B-buffer/kernel configuration.
- Non-zero submemory offsets (`m2_probe offset`): baseline and candidate produce identical failing outputs (parts A/B/C same max_tol_ratio 242323 / 1753.79 / 52972.9); new policy hit=false due `zero_offset` guard; gtest `test_gemm_f32` has 2 upstream skips "CPU does not support non-zero offsets". Documented pre-existing upstream limitation; not introduced/fixed by M3.
- Unaligned-but-valid pointers (offset 1 and 3 floats) PASS with hit=true; padded guard tests PASS with `pad_modified=0` for C padding.

## G. JIT memory safety evidence

- Extended probe (`tools/project05/m2_probe`, modes `guard`, `userscratch`, `unaligned`): Windows `VirtualAlloc` reserve with `PAGE_NOACCESS` guard pages before and after a committed data region; `edge=end` places the last byte of `md.get_size()` immediately before the right guard page and fills any prefix with 0xA5 canary; `edge=start` places the first byte immediately after the left guard page and fills trailing bytes with 0xA5 canary. For padded plain descriptors, the guarded size is `md.get_size()` (upstream layout allocation span, includes row padding), not the logical last element, so legal padding access is not misclassified as OOB. Inputs A/B are snapshotted and compared bitwise over their full descriptor allocation; C is checked with independent FP64 and sentinel padding; C padding modification count is recorded.
- Result: `memory/memory_safety.csv`, 79 rows, all PASS, hit=true in all, `canary_ok=1`, `inputs_unchanged=1`, `pad_modified=0`:
  - 66 guard rows total = 54 base/tail/M_chunks/thread rows (9 shape/thread combinations x A/B/C x end/start: base 2x2048x2304; N tail 32x2048x2312; both tails 2x2049x2312; K tail 2x2056x2304; M_chunks8 255x2049x2312 at 1t/P8; M_chunks7 ALL24 255x2049x2312; 256x4096x4104 (M_chunks8 P8 / 7 ALL24)) + 12 padded-stride rows (A/B/C, pad 8/16/24/32, end/start). All endpoints, prefix/trailing canaries, input-unchanged checks pass; no access violation.
  - 3 unaligned-pointer cases (offset 1, 3; tail shape) PASS, expected hit.
  - 10 user-scratchpad guard rows (5 shapes/thread configs x end/start) all PASS; total user scratchpad allocation guarded at both edges; `start_mod64=0`; scratchpad bytes observed 263,040 (1t)/1,051,392 (4t)/2,102,528 (8t)/6,307,072 (24t) equal `nthr*262,784+256`.
- Source/address capacity analysis: copy kernel writes each B block into per-thread region at `ithr*262,144 + slot*...`; max per-thread writes = `K_blk * wei_n_blk * 4 = 262,144 B` exactly equals `buffer_b_per_thread_sz`; K tail writes fewer rows; N tail writes 64-wide zero-padded row (`n>=ncolumns` writes zero, no source load, copy_utils.cpp:4771-4784); `max_b_stride <= INT32_MAX` check remains at utils.cpp:2712-2723; scratchpad booked `nthr*per_thread` with 128 B registry alignment slack per booking. Per-thread regions disjoint; no cross-thread sharing in library mode (offset by `ithr`). C/A/B logical indexing unchanged from upstream.
- Scope limitation: guard/canary probes cover tested shapes and both edges including tails/padding/multithreading; they cannot prove every possible instruction/address combination of JIT-generated machine code, and JIT code is not ASan-instrumented. No memory-safety defect was found in the tested domain.

## H. ASan effectiveness and negative control

- Existing `build/win-asan` uses MSVC `/fsanitize=address` for both `dnnl.dll` and `benchdnn.exe`; build log contains `LNK4044` for `/fsanitize=address` passed as linker flag (link.exe ignores it) and `LNK4302` (/DEBUG suggestion). **Real instrumentation verified**, not inferred:
  - `dumpbin /imports`: `dnnl.dll` and `benchdnn.exe` both import `clang_rt.asan_dynamic-x86_64.dll` and `__asan_report` symbols (10 references each); `dumpbin /dependents` shows runtime DLL.
  - object files: `brgemm_matmul_utils.obj` 8,435 `__asan` relocations, `brgemm_matmul.obj` 40,407, `brgemm_matmul_copy_utils.obj` 18,125 — matmul C++ paths are compiled with ASan checks.
- Minimal negative control outside oneDNN core: `tools/project05/asan_negative_control/` built with compile-only `/fsanitize=address` (no linker flag -> no LNK4044; only LNK4302 /DEBUG suggestion). `clean` run rc=0, no ASan report; error run (`vp[4]=42` on `new int[4]`) rc=1 and reports `AddressSanitizer: heap-buffer-overflow`, `WRITE of size 4`, with stack; proves runtime loads, detects a real C++ memory error and returns nonzero.
- ASan-instrumented probe against ASan `dnnl.dll`: reference mode0, mode11, guard B end, user-scratchpad end, independent concurrency, shared-user concurrency -> all rc=0/status PASS/no AddressSanitizer report. ASan `benchdnn.exe` sample `2x2048:2048x2304` -> rc=0, `tests:1 passed:1`, no report.
- Correct build recipe: pass `/fsanitize=address` in `CMAKE_CXX_FLAGS` only; objects carry defaultlib directive for `clang_rt.asan_dynamic-x86_64`; passing it to linker is invalid/redundant (LNK4044). Scope: C++ host code of oneDNN/benchdnn/probe is instrumented; external dependencies (VCOMP140, VCRUNTIME, Windows DLLs) are not; JIT-generated machine code is **not** ASan-instrumented; ASan pass does not imply absence of data races (ThreadSanitizer/UBSan unavailable on this host). Guard-page + concurrency + address analysis cover the JIT/scratchpad gaps.

## I. Concurrency and Scratchpad verification

- Upstream contract read from `doc/functional_api/programming_model/attributes_scratchpad.md` and `include/oneapi/dnnl/dnnl_types.h`: default build has `ONEDNN_ENABLE_CONCURRENT_EXEC=OFF`; library-managed scratchpad is thread-local per thread and primitives may be created/executed in parallel in their own threads; primitives are not fully thread-safe with library scratchpad when the same primitive is executed concurrently or migrated across threads; user scratchpad mode is thread-safe provided distinct scratchpad buffers are supplied to concurrent executions; upstream `tests/gtests/test_concurrency.cpp` exercises shared primitives with user scratchpads across parallel tasks. Forbidden/unsafe combinations (same primitive + shared/library scratchpad concurrently, shared user scratchpad buffer, cross-thread library-scratchpad migration) were **not** tested or promised.
- `concurrency.csv` (explicit mutex/condition-variable barrier, bounded worker/cycle counts, no random-sleep-based validation; all outputs verified with FP64 over all elements for M=2,N=2304 output 4608<=8192; different seeds/inputs/weights/outputs per worker; input unchanged checks):
  - `indep_omp1_w4c3`: 4 independent worker threads, each creates/executes/destroys its own engine/stream/primitive in its own thread (library scratchpad), cycles=3, varied shapes including M+31/M+64, K+1 tail, N+8/N+16 tails -> all PASS, 4 hit lines (cache misses across unique shapes), 3/3 cycles each.
  - `indep_omp8_w2c2`: independent primitives with inner OpenMP 8, 2 workers, 2 cycles -> PASS.
  - `shared_user_omp1_w4c3`, `shared_user_omp2_w4c2`, `shared_user_omp8_w2c2_all24`, `shared_user_omp24_w2c2`: one shared primitive (created with `scratchpad_mode::user`) executed concurrently by 2-4 workers, each with distinct per-worker user scratchpad memory, distinct stream, distinct A/B/C; 64-byte canary before/after each scratchpad checked each cycle; all PASS, worker_fail=0, `scratch_canary_ok=1` (explicitly parsed in log/status), same scratchpad never shared. One shared primitive + distinct user scratchpads is supported per upstream contract.
- Repeated create/destroy inside cycles across threads succeeded; primitive cache hit/miss counts visible via verbose hit lines; no crash, stale state, weight crosstalk, output mix-up or scratchpad overlap observed. Scratchpad size/total/offset contract verified in source (section B) and probes (section G).

## J. Adverse performance sample investigation (G1-G4)

Method: baseline = preserved clean `v3.14.2` benchdnn.exe+dll; candidate = formal Release; same host/compiler/ISA/f32 plain `ab/ab/ab`; `--mode=P --max-ms-per-prb=100`; alternating base/candidate process pairs; paired speedup = median of per-pair per-process min-time ratios; 7 pairs for G1/G2/G3 core/G4 validation (5 for G3 K/N variants and G4 controls); raw logs and CSVs in `evidence/m3/perf/`; no concurrent CPU-heavy commands during timing. Software copy counters are kernel counts, not PMU/DRAM traffic.

### G1. ALL24 adverse sample `16x2056:2056x2312` (7 pairs x 7 configs)

Common configuration in all configs: `M_blk=16, N_blk=64, K_blk=1024, M_chunks=1, N_chunks=37, K_chunks=3, LDB=64, wei_n_blk=64, use_buffer_b=1`, copy calls 111, software copy bytes 19,474,432 B, per-thread buffer 262,144 B (identical across configs); only thread count/affinity/scratchpad-base size differ (`model_perf_G1.csv`).

| Config (threads, mask) | base med ms | cand med ms | paired speedup med (range) | base/cand ctime ms | scratchpad base/cand B |
|---|---:|---:|---:|---:|---:|
| 1t (1, 0x1) | 2.0166 | 1.5924 | 1.172x (1.124-1.309) | 0.0121/0.0116 | 768 / 263,040 |
| T4 (4, 0x55) | 0.5287 | 0.4561 | 1.155x (1.112-1.203) | 0.0112/0.0138 | 2,688 / 1,051,392 |
| P8 (8, 0x5555) | 0.2633 | 0.2342 | 1.070x (1.017-1.148) | 0.0113/0.0144 | 5,248 / 2,102,528 |
| P16 (16, 0xFFFF) | 0.4074 | 0.2654 | 1.481x (1.337-1.931) | 0.0125/0.0149 | 10,368 / 4,204,800 |
| ALL24 (24, 0xFFFFFF) | 0.3481 | 0.3708 | **0.947x (0.829-1.052)** | 0.0128/0.0159 | 15,488 / 6,307,072 |
| E8 (8, 0xFF0000) | 0.6891 | 0.7784 | **0.884x (0.876-0.911)** | 0.0200/0.0274 | 5,248 / 2,102,528 |
| MIX16 (16, 0xFF5555) | 0.3460 | 0.3755 | **0.930x (0.841-1.145)** | 0.0123/0.0151 | 10,368 / 4,204,800 |

Findings: M2's ALL24 adverse sample reproduces (median 0.947x; range includes >1 due process variance). Controls rule out M_chunks, blocking, LDB, copy-call/byte volume and scratchpad-size variation (identical values across configs). Same thread count 8 with P8 vs E8 isolates CPU affinity/heterogeneity: P8 +7.0%, E8 -11.6% (stable range), while MIX16 and ALL24 are negative; P-core configurations T4/P8/P16/1t are strongly positive. P16 is notable: baseline degrades under SMT (0.263 P8 -> 0.407 P16 ms) while candidate stays ~0.26 ms, so the ratio rises to 1.481x; this shows thread/SMT/chunk scheduling matters independently. 37 N-chunks over 24 threads yields 13 threads with 2 chunks and 11 with 1 chunk (2:1 work-unit imbalance) versus 8 threads 5/4 chunks; heterogeneous E-core stragglers plus extra copy traffic/L3 footprint (19.5 MB original B + 6.3 MB scratchpad vs baseline small scratchpad) are consistent with the loss, but without PMU we do not claim a single isolated microarchitecture cause. We do **not** attribute the effect solely to "E-cores"; controlled thread-count/affinity/SMT measurements show a heterogeneous-core + work-mapping interaction, and copy path cost is modest but nonzero.

### G2. Small-M scan `M=2,4,8,16,32 x 4096x4104` (7 pairs P8 and ALL24)

All copies = 260 / 68,157,440 B for every M (M_chunks=1, N_chunks=65, K_chunks=4), scratchpad 2,102,528 B P8 / 6,307,072 B ALL24, blocking unchanged; candidate absolute time is stable while baseline has large process/stride variability.

| M | P8 speedup med (range) | ALL24 speedup med (range) |
|---:|---:|---:|
| 2 | 1.139x (1.071-1.506) | 1.055x (0.695-1.215) |
| 4 | 1.283x (1.014-1.458) | 1.145x (0.884-1.226) |
| 8 | 1.439x (1.042-1.717) | 1.271x (1.162-1.340) |
| 16 | 1.517x (1.052-1.823) | 1.391x (1.213-1.447) |
| 32 | 1.528x (1.096-1.913) | 1.485x (1.404-1.801) |

M2's reported `8x4096x4104` range 0.895-1.151x was not reproduced as a negative median in the fresh 7-pair run: median is 1.439x P8 (range lower tail 1.042) and 1.271x ALL24. Baseline times vary strongly (see raw CSV; e.g., P8 base 1.47-2.43 ms at M=8); individual noisy pairs can be below 1.0 (ALL24 M=2 0.695, M=4 0.884), but medians are positive and candidate times are tightly bounded. Copy cost is not observed to dominate amortization at this large-B/stride working set; process/turbo/background variance remains the dominant source of small-M ratio fluctuation.

### G3. Multi-M-chunk cost and K/N dependence

- Core shape 256x4096x4104 across thread counts (7 pairs): copy calls/bytes grow exactly with M_chunks (1/2/4/8/7 chunks -> 260/520/1040/2080/1820 calls; 68.16/136.31/272.63/545.26/477.10 MB software bytes); speedups remain positive 1.210x (1t) / 1.188x (T2) / 1.152x (T4) / 1.139x (P8) / 1.619x (ALL24). Scratchpad does not grow with M_chunks (only with threads). No severe repeated-copy regression or resource anomaly; repeated copy cost is amortized by compact-layout benefit (see L for cost formula).
- K/N variants (5 pairs): P8 speedups 1.060x (256x2048x4104), 3.196x (256x4096x3072), 4.072x (256x4096x6144), 1.201x (256x8192x2312); ALL24 1.368x, 2.187x, 3.045x, 1.118x. Benefit depends strongly on N/stride/working set/M_chunks; occasional outlier pairs (e.g., candidate 31 ms in 256x8192x2312) widen ranges (min 0.606x P8, 0.779x ALL24) but medians are positive. Raw ranges and logs retained.

### G4. Threshold reasonableness and independent validation set

Predefined new validation set `scripts/project05/m3_shapes_validation.txt` (not used for threshold selection), 7 pairs, P8 and ALL24:
- P8: 9/10 medians positive (1.057x-4.641x); single negative `2x2048:2048x2304` 0.821x (range 0.376-0.997; base 0.0781 ms vs cand 0.0985 ms, candidate range 0.0936-0.2076 ms).
- ALL24: 7/10 positive (1.118x-3.134x); negatives: `2x2048:2048x2304` **0.524x** (range 0.469-0.644), `6x3072:3072x2368` 0.867x (0.757-0.947), `20x2056:2056x2368` 0.911x (0.843-0.995). All negatives have small absolute times (~0.075-0.44 ms), small M (2/6/20), and B size 18.9-29.1 MB (fits 30 MB L3 on this host); worst absolute delta at 2x2048x2304 ALL24 is ~0.064 ms/execution.
- Large positive examples: 40x3072x3072 2.715x P8 / 2.065x ALL24; 160x2048x6144 4.641x / 3.134x; 256x8192x3072 3.280x / 2.283x; 224x3072x4104 1.185x / 1.452x; 255x2056x2368 1.170x / 1.158x.
- Controls outside domain (5 pairs P8, hit=false): `32x2048:2048x2296` 1.123x (0.767-2.067), `257x2048:2048x2304` 1.055x (0.915-1.874), `32x2047:2047x2304` 0.969x (0.898-1.076), pow2 `32x4096:4096x4096` 1.021x (0.988-1.065); candidate/baseline use identical code path (scratchpad equal; pow2 existing 2,102,528 B both); ratio spread confirms process-level noise at sub-ms sizes rather than code change.
- Root-cause analysis: copy traffic per MAC is approximately `copy_bytes / (M*K*N) = 4*M_chunks/M * (N_chunks*64/N) bytes/MAC` -> ~2 bytes/MAC at M=2 (M_chunks=1), 0.2 at M=20, 0.125 at M=256 with M_chunks=8. When B is cache-resident (18.9-29.1 MB in 30 MB L3) and M is tiny, the extra copy pass (read original B + write compact buffer + re-read compact buffer) adds cache-bandwidth work with little locality gain, so baseline direct path can win; when B exceeds cache or stride is cache/TLB-hostile (e.g., 2x4096x4104 = 67 MB), compact copy wins even at M=2. Conflicting nearby points (`20x2056:2056x2304` positive 1.095x ALL24/1.394x P8 in follow-up 7-pair check vs `20x2056:2056x2368` 0.911x ALL24/1.057x P8; `2x2048x2304` negative at M=2 vs `2x4096x4104` positive at M=2) show the boundary is sensitive to exact stride/cache behavior and not separable by a single simple threshold on M, N, K, M*N*K or B size without sacrificing validated positive shapes. No shape blacklist or overfit threshold was introduced. This is recorded as a residual performance-domain limitation for M4 (P2-class performance issue, not a correctness/memory defect).

## K. Empirical thresholds and applicability-domain conclusion

- `M<=256`, `N>=2304`, `K>=2048`, `N%8==0`, non-pow2 N, zero-offset/default-attr/plain/static-2D contract verified at all boundary +/-1 cases and large legal shapes (N=12288, K=8192); predicate hit/fallback matches exactly; no correctness defect.
- The domain is not uniformly positive under all thread/affinity/work-size combinations: G4 independent validation has a small-M + cache-resident-B + high-thread corner with repeatable negative samples (worst 0.524x ALL24 / 0.821x P8 on 2x2048x2304; 0.867x/0.911x ALL24 on two other small-M/small-B shapes), and G1 has ALL24/E8/MIX16 ~6-12% losses on 16x2056x2312. P8 large/medium work and all target/validation majority remain strongly positive (up to 4.6x in M3 validation/5.25x M2 target).
- No M3 predicate change: evidence does not support a portable, non-hardware-specific general cost condition that removes all negative corner cases while preserving validated wins; task rules prohibit shape blacklists and training/testing on the same batch. Thresholds remain empirical on this host and are a known cross-hardware risk; M4 must evaluate a cache/stride-aware copy-benefit cost model with a pre-reserved fresh validation set if any change is attempted.
- Attribute completeness: `fpmath bf16`/`acc_mode relaxed` are legal but inert for AVX2 f32 kernel config (bf32 AMX-only/acc-mode AMX-only); zero points f32 are rejected upstream for this path; dropout/precomputed reductions rejected/skipped upstream; reduce desc is internal-only (public MatMul API passes nullptr), and predicate excludes `with_reduce`; decompression/sparse/blocked/transposed/runtime/batch/broadcast/offset paths excluded and parity-verified.

## L. Newly found defects and evidence

- **Core correctness/memory/config/concurrency defects: none confirmed.** No P0/P1/P2 correctness, memory-safety, scratchpad/race, configuration or diagnostic defect was found in the 62-line M2 change; no source repair was applied. `git diff b0a357a25d -- src` is empty.
- **Documentation inconsistency corrected (P3):** PERFORMANCE.md section 11.2 erroneously said the final M2 added an `M_chunks==1` guard; M1 design summary mentioned it, but neither the M1 prototype nor M2 formal implementation included it, and M3 independently verified M_chunks>1 (sections D/J). Corrected in PERFORMANCE.md; historical M1/M2 reports/evidence preserved, with the authoritative mechanism wording at top of this report.
- **Pre-existing upstream limitations confirmed, not introduced (not repaired):** non-zero submemory offsets unsupported by upstream brgemm matmul (baseline=candidate identical failing probe outputs; gtest 2 skips; excluded by zero_offset guard); zero points on plain f32 rejected (unimplemented/failed same baseline); packed sparse skipped on AVX2 (AMX-only); transposed C skipped; dropout skipped; ftz/daz beyond default MXCSR not promised. Clean v3.14.2 baseline shows same behavior where tested; no upstream fix project started.
- **Residual performance limitation (P2-class performance, no correctness impact):** G4/G1 negative samples documented in sections J/K; disposition = keep correctness-hardened predicate unchanged in M3 (no shape-list hacks/no overfit tuning), record as M4 performance-audit input with fresh independent validation requirement. Before/after repair evidence is N/A because no source change; exact reproduction commands and raw logs retained.

## M. Complete regression results

- Release/Debug `test_matmul.exe --gtest_brief=1`: 47 passed, 17 skipped, 0 failed both (same historical "Engine does not support this data type" skips; no test modified).
- Release/Debug `test_gemm_f32.exe --gtest_brief=1`: 117 passed, 2 skipped, 0 failed both (historical "CPU does not support non-zero offsets" skips).
- Release/Debug `api-c.exe`: exit 0 both; `ctest -C Release -R "^(api-c|test_matmul)$"`: 2/2 passed.
- benchdnn smoke `--matmul --mode=C --dt=f32 --batch=inputs/matmul/test_matmul_smoke`: candidate and clean baseline both `tests:250 passed:131 skipped:113 mistrusted:6 unimplemented:0 invalid_arguments:0 failed:0 listed:0`. All 6 MISTRUSTED entries (`smoke_mistrusted_m3.txt`) are `--impl=ref_int8:any` s8/u8 quantized-fusion cases (clip_v2/gelu/precomputed reductions/bf16 scales), **0 involve `brg_matmul:avx2` or `--dt=f32` or the new policy**. benchdnn marks MISTRUSTED when `zeros_percent > zero_trust_percent && nelems >= 10` (`tests/benchdnn/utils/compare.cpp:605-606`), i.e. output-zero trust check, not a policy path; recorded as MISTRUSTED, **not** counted as PASS.
- benchdnn `shapes_2d`: 10/10 passed; bitwise `--mode=B` sample incl. hit shape 32x4096x4104: 4/4 passed; Debug benchdnn hit/tail samples (32x2048x2304, 2x2049x2312): 2/2 passed with hit=true.
- M2 216-case regression matrix (36 cases x 6 configs 1t/T2/T4/P8/ALL24/default): all 6 configs `ALL PASS: 36 cases` (`evidence/m3/regression/regression_m3_reg*.csv`; console `run_regression_all.log`).
- Independent FP64 probe suite: 59 probe checks (30 reference boundary/large/tail cases + 24 numerical mode runs + baseline parity/offset/mchunks rows), offset documented limitation — `failures: none`; benchdnn descriptor/attribute boundary 36/36 parity/hit PASS; config matrix 35 rows.
- Guard/user-scratchpad/unaligned: 79/79 PASS; concurrency 6/6 scenarios PASS; ASan artifact check/negative control/6 ASan probe runs/benchdnn sample PASS; perf G1-G4 all runs completed (medians/ranges in section J).
- Upstream test/test-data files untouched; SKIP/MISTRUSTED explicitly retained and not converted to PASS.

## N. Cross-hardware and runtime limitations

- M3 evidence is from a single Intel Core i7-14650HX laptop, Windows 11/MSVC 19.44, AVX2 (`avx2_vnni` effective; f32 MatMul uses `brg_matmul:avx2`), OpenMP MSVC vcomp 2.0 runtime. No AVX-512/AMX; no other physical AVX2 CPU available; no hardware purchase.
- WSL2 has no registered Linux distro; GCC/Clang, objdump/readelf, perf, usable Python, TBB/threadpool runtime, UBSan/TSan/Linux ASan are unavailable. WSL2 on the same CPU would not constitute independent hardware validation anyway. Therefore no claim of universally stable speedup on all AVX2 CPUs is made.
- Hybrid P/E/SMT sensitivity is directly measured (P8 vs E8 vs MIX16 vs ALL24 vs P16 in G1/G4); thresholds are empirical and may be suboptimal on other AVX2/cache/hybrid machines. No i7-14650HX product-name hardcoding exists in library code; the policy uses ISA/dtype/shape predicates only. Future cross-platform runs can reuse the probe source (FP64/config/concurrency/strided paths portable; Windows guard-page path uses `VirtualAlloc`), upstream benchdnn/gtest commands, and the shape lists/scripts; on Linux adapt the guard allocation/script paths and rebuild with GCC/Clang + ASan/UBSan/TSan when available.

## O. Long-term test assets

- Extended shared probe: `tools/project05/m2_probe/m2_probe.cpp` + `CMakeLists.txt` (reused M2 probe; now supports reference modes 0-11, guard target A/B/C + edge end/start + pad, userscratch, strided parts A/B/C/ALL, unaligned, offset, config, pd_threads, concurrent independent/shared_user). Build:
  `cmake -S tools\project05\m2_probe -B build\tools\m2-probe -G "Visual Studio 17 2022" -A x64 -DONEDNN_ROOT=... -DONEDNN_BUILD_DIR=...`; baseline probe uses same source linked against baseline DLL copy (`build/tools/m2-probe-baseline`).
- Minimal ASan negative control: `tools/project05/asan_negative_control/asan_negative_control.cpp` + `CMakeLists.txt` (clean and heap-buffer-overflow modes; built compile-only `/fsanitize=address` by `run_m3_asan.ps1`).
- Long-term scripts (worked in M3, all restore environment/affinity, fail via nonzero exit on unexpected results):
  - `scripts/project05/run_m3_correctness.ps1` — boundaries, FP64 modes, benchdnn descriptor/attribute parity, config matrix, same-PD thread sweep, M_chunks reference runs.
  - `scripts/project05/run_m3_memory_safety.ps1` — guard-page A/B/C end/start, tails/M_chunks/threads/padded/un-aligned/user-scratchpad.
  - `scripts/project05/run_m3_concurrency.ps1` — independent and shared-user concurrency scenarios.
  - `scripts/project05/run_m3_asan.ps1` — artifact instrumentation check, negative control, ASan probe/benchdnn samples, scope notes.
  - `scripts/project05/run_m3_upstream.ps1` — gtests Release/Debug, api-c, ctest, smoke candidate+baseline, shapes_2d, bitwise, Debug benchdnn.
  - `scripts/project05/run_m3_adverse_perf.ps1` — G1-G4 sections using existing `run_m2_ab_bins.ps1`/`summarize_m2_ab.ps1` (reused, no duplicate A/B engine); shape lists `m3_shapes_g1.txt`, `m3_shapes_g2.txt`, `m3_shapes_g3_core.txt`, `m3_shapes_g3_kn.txt`, `m3_shapes_validation.txt`, `m3_shapes_controls.txt`.
  - Reused unchanged: `scripts/project05/run_m2_regression.ps1` (216-case matrix), `scripts/project05/run_m2_probes.ps1` (old M2 evidence retained), `run_baseline.ps1`.
- All new evidence committed under `docs/project05/evidence/m3/` with index `docs/project05/evidence/m3/README.md`; M2 evidence untouched.

## P. Local commits

- Fixed upstream base: `4db284662a37cf46401655b5ee99391d9de52c00` (tag `v3.14.2`).
- M2 formal source commit: `b0a357a25dddba1986ab241477d6f8293cd1a7f3`.
- M2 final record commit (M3 start HEAD): `ee3452cff9afcde50936f6df38d453f217163e57`.
- M3 test assets/evidence checkpoint commit: `d46dc23910230db3a23790511e9061585bf3c0d8` (`project05: add M3 correctness hardening tools and evidence`).
- M3 report/state/PERFORMANCE documentation update is the following local commit on `project05/main`. All commits local only; no push, no tag, no history rewrite; upstream history preserved.

## Q. M4 performance audit preparation

1. Resolve/revisit performance-domain residual with a pre-reserved fresh independent validation set: G4 small-M/cache-resident-B/high-thread negatives (worst 0.524x ALL24, 0.821x P8) and G1 ALL24/E8/MIX16 losses; evaluate a portable cache/stride/copy-cost model (no product-name or shape blacklists; must preserve validated wins; no tuning/testing on same batch).
2. Extend paired A/B coverage across 1t/T2/T4/P8/P16/ALL24/E8/MIX16, target+validation+non-target sets, M_chunks configs, K/N/tail/working-set sweeps, cold/warm cache and primitive creation/reuse cost; keep 7+ paired alternating processes and report min/avg, medians and ranges.
3. Validate on other AVX2 hardware if available and on Linux/GCC/Clang (ASan/UBSan/TSan) + other threading runtimes; WSL2 same-CPU is not independent hardware evidence. Adapt guard probe to POSIX `mmap`/`mprotect` there.
4. Re-check upstream main overlap (#6671/#6717/#6718 AVX-512-only family, #5894 GEMV transA, #6177/#6316 thread limit, other matmul PRs) before finalizing; keep formal branch clean of diagnostic env/instrumentation.
5. Produce M4 final performance report; update AGENTS/STATE/PERFORMANCE; do not push/tag until explicitly authorized.

## R. Final conclusion

M3 independently re-reviewed the actual M2 62-line core change (without relying on M2's report), verified complete predicate/attribute/memory-descriptor boundaries, extended applicability to M_chunks=1,2,3,4,7,8 across thread counts with same-PD contract checks, hardened numerical correctness (FP64 bound, identity/zeros/positive/negative/mixed/cancellation/subnormal/NaN/Inf, repeat/weight-change), and produced strong JIT edge evidence (guard pages + canaries for A/B/C both edges, padded strides, tails, M_chunks>1, multithreading, unaligned pointers, user scratchpad) and concurrency evidence under the documented upstream contract (independent primitives with library scratchpad; shared primitive with distinct user scratchpads). ASan effectiveness was proven with a real negative control and artifact/object inspection; LNK4044 was explained as a redundant ignored linker flag while compiler instrumentation/runtime loading were verified. All formal regressions pass (216-case matrix, gtests Release/Debug, api-c, ctest, smoke/shapes/bitwise/Debug samples; 6 MISTRUSTED analyzed and not policy-related; SKIPs preserved as SKIPs). No P0/P1/P2 correctness, memory-safety, configuration, diagnostic or concurrency defect was found in the core change; core source is unchanged from M2. Adverse performance samples were reproduced and controlled (G1), small-M fluctuation re-measured (G2), repeated M_chunk copies verified acceptable (G3), and threshold validation revealed a bounded small-M/cache-resident/high-thread negative corner (G4) that is documented honestly as a residual performance-domain limitation for M4 without shape-list hacks or overfit tuning.

**M3 gate: PASS — READY FOR M4 PERFORMANCE AUDIT** (correctness/memory/concurrency hardening complete; residual performance-domain limitation explicitly carried to M4 with evidence and fresh-validation requirement). Stop after M3; await M4 formal authorization. No push, no Release tag.
