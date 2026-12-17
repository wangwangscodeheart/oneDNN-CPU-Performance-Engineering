# PROJECT 05 (老五) — M1 Optimization Design & Mechanism Validation

**AVX2 FP32 BRGEMM MatMul · B-Buffer Traffic · Cache Blocking · Execution Heuristics**

- Date: 2026-12-17
- Fixed source: oneDNN `v3.14.2`, commit `4db284662a37cf46401655b5ee99391d9de52c00`
- Development branch: `project05/main` (tracked working tree unchanged; no core modification)
- Isolated experiment worktree: `D:\_w05_m1_exp` (detached at `4db284662a`, diagnostics/prototype only; patch in `evidence/m1/exp_worktree_diff.patch`)
- M1 gate result: **PASS — READY FOR M2 IMPLEMENTATION** (formal M2 code not implemented; awaiting review/M2 authorization)

---

## A. Repository and baseline

- Workspace: `D:\oneDNN-CPU-Performance-Engineering`.
- `project05/main` HEAD is still the fixed upstream commit `4db284662a37cf46401655b5ee99391d9de52c00` (`v3.14.2`). `git diff --stat` is empty; no tracked oneDNN source/test file was modified in M1.
- Remotes: `upstream = https://github.com/uxlfoundation/oneDNN.git`; `origin = git@github.com:wangwangscodeheart/oneDNN-CPU-Performance-Engineering.git` added in M1. `git ls-remote origin` returned no refs (empty repository) and nothing was pushed/committed.
- M0 baseline, build configuration, scripts, affinity masks and raw evidence were preserved:
  - Release/Debug builds: `build/win-release`, `build/win-debug` (VS 2022 x64, MSVC 19.44, CPU-only, `ONEDNN_CPU_RUNTIME=OMP`, shared `dnnl.dll`, benchdnn + gtests).
  - M0 baseline evidence: `docs/project05/evidence/perf_*.csv`, `summary_*.txt`, `PROJECT05_M0_REPORT.md`, `PERFORMANCE.md`.
- M1 experimental infrastructure (isolated, not part of the formal build):
  - `D:\_w05_m1_exp` worktree configured/built Release (`configure_exp_release.log`, `build_exp_release.log`).
  - Diagnostic/config-override build in that worktree only: `ONEDNN_M1_DIAG` prints configuration and software copy/kernel counts; `ONEDNN_M1_COPYB_MODE=on|off|policy` and `ONEDNN_M1_MBLK/NBLK/KBLK/MCHUNK` are temporary experiment controls. The formal branch has none of these.
  - `tools/project05/m1_probe` (built into `build/tools/m1-probe`) for lifecycle/cache-state measurements; m1_probe-exp uses the diagnostic DLL.
- Measurement notes for M1:
  - Same host/toolchain/threads/affinity as M0. Unless stated: f32 `ab/ab/ab`, P8 pinned (`OMP_NUM_THREADS=8`, mask `0x5555`), benchdnn `--mode=P`, `%time` min per process.
  - The plain direct-B path has high process-to-process variance (hundreds of microseconds to >1 ms on shape `32x4096:4096x4104`, likely layout/address-sensitive); sequential baseline/candidate runs also showed ~3–6% global drift. Final policy validation therefore used **5 interleaved/alternating base-candidate process pairs** (`scripts/project05/run_m1_ab.ps1`), and conclusions below use the paired summary (`evidence/m1/summary_m1_ab.txt`) unless marked as diagnostic. Earlier sequential/forced-mode runs are retained as mechanism evidence with their noise caveats.

---

## B. AVX2 FP32 MatMul complete source call chain

Three phases are strictly separated:

### B.1 Primitive descriptor creation / configuration (no JIT code yet)

| Step | Location | Behavior / contract |
|---|---|---|
| Public API | `include/oneapi/dnnl/dnnl.h:3774` `dnnl_matmul_primitive_desc_create` → `src/common/matmul.cpp:645` `matmul_desc_init`, create at `799` | validates public args, builds `matmul_desc_t` |
| Implementation selection | `src/common/primitive_desc_iterator.hpp:45` → `src/cpu/cpu_engine.hpp` → `src/cpu/matmul/cpu_matmul_list.cpp:120` `get_matmul_impl_list`; list `77–105` | on this host ISA `avx2_vnni`, f32 candidates are `brgemm_matmul_t<avx2_vnni_2>`, `<avx2_vnni>`, `<avx2>`, then `gemm_f32_matmul_t` (`104`). `check_isa_with_datatype` (`src/cpu/x64/matmul/brgemm_matmul_utils.cpp:247–293`, f32 rule at `250–251`) accepts f32 only for `avx512_core` or `avx2`, so `brgemm_matmul_t<avx2>` (`brg_matmul:avx2`) is selected |
| PD init | `src/cpu/x64/matmul/brgemm_matmul.cpp:138` `brgemm_matmul_t<isa>::pd_t::init` | dtype/attr/bias/reduce checks; calls `init_brgemm_matmul_conf` at `341` |
| Config entry | `src/cpu/x64/matmul/brgemm_matmul_utils.cpp:1907` `init_brgemm_matmul_conf` | zero-init `bgmmc`, set `isa`, `nthr = dnnl_get_max_threads()` (`1917`), dtypes, attrs, GEMV applicability (`2294`), tags (`2333`/`2389`), `wei_n_blk` (`2396`), `blocked_B` (`2398`), `transposed_B` (`2399`), `use_buffer_b = bm_conf_utils.use_buffer_b()` (`2401`) |
| B-buffer decision | `src/cpu/x64/matmul/brgemm_matmul_utils.hpp:372–407` `brgemm_matmul_conf_utils_t::use_buffer_b()` | early returns for runtime N/special dtypes/scales/GEMV/AMX; AVX2 f32 heuristic at `392–406`; plain B copy if `N>=128 && is_pow2(N)`; AVX2 SIMD tail copy if `N>64 && N%8!=0 && !blocked_B`; transposed/acbd/adbc copy |
| Tags/flags/aux | `utils.cpp:2389–2612` | `set_or_check_B_tag`; `set_or_check_tags`; `set_or_check_B_tag`; `set_B_flags`; if `use_buffer_b && wei_n_blk>N_blk && N!=N_blk`, `wei_n_blk = rnd_up(N_blk, cacheline/(vnni*b_dt_sz))` = multiple of 16 for f32 (`2588–2610`) |
| Thread heuristic | `utils.cpp:1640–1681` `prefer_single_thread_avx2_f32`; call `2573` | binary 1-vs-all decision for small f32 AVX2 GEMM/GEMV; may set `bgmmc.nthr=1` |
| Blocking heuristic | call `utils.cpp:2580`; `compute_blocking_heuristic` `1821`; dispatch `1890–1897`; `compute_blocking_heuristic_avx2_f32` `1446–1522` | selects M_blk, N_blk, N_chunk_size, K_blk, nthr_k via `matmul_avx512_blocking_params_t` (`914–1111`); `update_configuration` `1901` writes them to `bgmmc` |
| Tail/LDB/chunks | `utils.cpp:2614–2644` | `M_tail/N_tail/K_tail`; `LDB = get_actual_LDB()` (`hpp:409–424`: `wei_n_blk` when `use_buffer_b`, else B memory-descriptor stride for plain); `LDC/LDD`; `init_aux_values` (`2852–3083`) computes chunks, `LDB2`, `buffer_b_per_thread_sz` |
| Stride checks | `utils.cpp:2661–2680` | `max_a_stride`, `max_b_stride = K_blk*(use_buffer_b ? copy_B_wei_stride : LDB*b_dt_sz)`, `max_c/d_stride <= INT32_MAX`; rejects incompatible strides |
| Scratchpad booking | `utils.cpp:3085–3154` `init_scratchpad`; call from `pd_t::init` at `cpp:539–540` | `key_brgemm_primitive_buffer_b` booked as `nthr * buffer_b_per_thread_sz` when `use_buffer_b` (`3098–3100`); batch elements `3088–3092`; optional A/C/reduce/comp buffers |
| BRGEMM descriptors | `brgemm_matmul.cpp:394–537` (pd_t::init loop) | for main/tail M/N/K/batch/init/prefetch/prefetch kernels: `brgemm_desc_init` (`441`, `LDB=bgmmc_.LDB`), postops (`470`), attributes (`483–527`), finalize (`528`); `wsp_tile_per_thr_bytes` (`535`) |

### B.2 JIT generation (primitive creation)

- `brgemm_matmul_t<isa>::init` (`brgemm_matmul.cpp:546–634`):
  - loops over kernel indices and calls `brgemm_kernel_create(&ker, pd()->get_brg_desc(idx))` (`568`); IR BRGEMM/GEMV kernels are attempted first in `src/cpu/x64/brgemm/brgemm.cpp:704–728`, otherwise Xbyak `jit_brgemm_kernel_t` (AVX2 f32).
  - if `bgmmc.use_buffer_b && !packed_sparse_weights` → `create_brgemm_matmul_copy_b(copy_B_kernel_, &bgmmc)` (`593–594`; factory `brgemm_matmul_copy_utils.cpp:7104–7193`, AVX2 f32 selects `jit_brgemm_matmul_copy_b_f32_t<Ymm>` at `7150–7155` or transposed kernel at `7115–7123`).
  - optional copy-A (`596–597`), reducers/accumulators (`604–621`), per-MN compensation kernel (`629–631`).
- Copy-B f32 kernel (`brgemm_matmul_copy_utils.cpp:4606–4871`): context `copy_utils.hpp:28–54` carries `src/tr_src/current_K_iters/current_K_pad/current_N_blk/dynamic_src_stride`; body loops `k=0..K_iters` and `n=0..wei_n_blk` in `simd_w=8` steps, uses `load_bytes` for tail columns on AVX2, and writes zeros when `n >= current_N_blk` (`4771–4775`) — tail padding is handled in the copy buffer; no transpose for plain `ab` f32 (`tr_src_stride = LDB*sizeof(f32)`).

### B.3 Execution

| Step | Location | Behavior |
|---|---|---|
| Entry | `brgemm_matmul.hpp:83–85` `execute` → `brgemm_matmul.cpp:662` `execute_body` | builds `brg_matmul_exec_ctx_t` (`1689`) from `ctx`, `pd` and `matmul_helper_t` |
| Buffer binding | `brgemm_matmul.cpp:1719–1761` | `buf_B_ptr_ = scratchpad.get<char>(key_brgemm_primitive_buffer_b)` if `use_buffer_b` (`1740–1742`); per-thread B pointer = `ithr * buffer_b_per_thread_sz` (`2244–2253`) |
| Thread team | `brgemm_matmul.cpp:1980–2022`; `parallel(num_threads, ...)` `671–673` | `nthr_ = min(dnnl_get_current_num_threads(), bgmmc.nthr)`, `nthr_k_`, `nthr_bmn_`, `num_threads_used_`; `balance211` over M/N/batch chunks (`696–701`; `src/common/dnnl_thread.hpp:268`) |
| Chunk loops | `brgemm_matmul.cpp:715–820` | iterate `(mc, nc)` chunks; inside: `kc` (`K_chunks`), `nb` (N block indices within chunk), `mb` (M block indices), `kb` (K blocks) |
| Copy trigger | `brgemm_matmul.cpp:797–800` | `if (use_buffer_b && mb == m_start && !skip_copy_b) copy_b_chunk_in_buffer(...)`; `skip_copy_b` true only if previous iteration had same `nb`, `kc`, and batch (`782–786`) |
| Copy A | `brgemm_matmul.cpp:802–804`, `1486–1543` | only if `use_buffer_a`/tail; not required for f32 AVX2 plain large shapes (`prefer_copy_a_heuristic` `utils.cpp:1604–1624` requires `M>=1024 && lda_big_pow2`) |
| Copy-B call | `brgemm_matmul.cpp:1546–1664` | `ctx.current_N_blk = get_N_kernel_size(n_blk_idx)`, `ctx.dynamic_src_stride = copy_B_wei_stride`; loops `gb` x K blocks (`1652–1657`) + K tail (`1658–1662`), calls `copy_B_kernel_` per block |
| Compute | `brgemm_matmul.cpp:831–1032` `compute_kernel` | picks main/tail kernel index (`get_brg_kernel_idx` `58–124`, `129–135`), builds `brgemm_batch_element_t` pointers (`init_brgemm_batch_elements_values` `2179–2202`), B pointer = buffer ptr if `use_buffer_b` else direct `get_data_B_kn_ptr` (`2111–2131`, `2195–2197`), executes `brgemm_kernel_execute` (`920`) or `..._postops` (`945`/`985`), handles K-tail kernel (`1006–1028`) |
| Data layout | `utils.cpp:2737–2744`, `2932–2956` | buffer layout comment: `[n = n_blk/LDB][k = k_blk/wei_k_blk][k = wei_k_blk/vnni][n = LDB][k = vnni]`; f32 vnni=1, wei_k_blk=16; `buffer_b_per_thread_sz = tr_b_dt_sz * rnd_up(N_blk,LDB) * rnd_up(K_blk,wei_k_blk) * brgemm_batch_size * K_chunk_size` |
| Output/postops | `brgemm_matmul.cpp:985–1031`, `824–825` | postops/bias/scales applied in BRGEMM post-op call; K reduction / partial results outside; default target shapes have no postops |

---

## C. `use_buffer_b` real responsibilities and activation conditions

### C.1 Answers to the required questions

1. **Optimization or required layout conversion?** Both, depending on path. For plain non-transposed f32 AVX2 (`ab`), the BRGEMM kernel can consume plain B directly with `LDB = B row stride`; here copy-B is a **performance/layout-compaction optimization** that also zero-pads N tails for the AVX2 SIMD-tail case. For transposed `ba`/`acb`/`adbc`/`acbd` layouts, blocked/prepacked-free layouts, runtime N, scales-in-buffer, special dtypes (`bf16/f16` with int weights, `f8`, etc.), and AMX paths, copy-B performs required data conversion/transpose/quant parameter application/blocking; it is not generally optional.
2. **When must B-buffer be enabled?** Runtime N (`is_runtime_N`), xf16/fp8, `bf16/f16/f32` with int weights, grouped int8 quantization with certain ZP/int4, `apply_scales_in_buffer_b`, AMX conditions, transposed B tags, `acbd`/`adbc`, and AVX2 f32 `N>64 && N%8!=0 && !blocked_B` (SIMD tail safety/performance; AVX2 has no mask registers).
3. **When does current implementation allow bypass?** Plain `ab` B on AVX2 f32 for `N<128` or non-pow2 N with `N%8==0`/`<=64`, GEMV (`is_gemv → false`), blocked prepacked B (`blocked_B=true`, plain/blocked kernel-native tag), and several non-transposed non-AVX2 paths where direct B stride is acceptable.
4. **Irregular N or K tail?** With buffer: copy kernel `current_N_blk = N_tail` (if tail block) and `current_N_blk = N_blk` otherwise, writes zeros for `n >= current_N_blk` up to `wei_n_blk`, and K blocks/tail use exact `current_K_iters` (`K_tail`). Direct AVX2 f32 path handles N multiples of 8 (tail kernel `vN = N_tail`); N%8!=0 is forced to copy.
5. **Padding/alignment/stride/LD/transpose?** Yes: `use_buffer_b` changes `LDB` from plain memory stride (`md_ldb = B_strides[1]/b_dt_sz`) to `wei_n_blk` (rounded to cacheline element granularity = 16 f32 for AVX2), sets `LDB2`, allocates buffer, and selects a copy kernel. Transpose is done by `jit_brgemm_matmul_copy_b_transposed_t` (not selected for plain ab f32); plain copy kernel only compacts/pads.
6. **BRGEMM batch address construction?** Yes: `get_buf_B_ptr` offsets by `ithr*buffer_b_per_thread_sz + k_blk_local*buffer_b_k_brg_stride + gb*buffer_b_gb_stride` (`2244–2253`); `get_buf_B_k_ptr` for unaligned/grouped K (`2260–2275`); batch elements use these pointers when `use_buffer_b`.
7. **Post-ops/runtime dims/batched dependency?** Runtime N forces buffer true; post-ops/bias/scales/ZP do not change `use_buffer_b` for plain f32 AVX2 (copy kernel can additionally apply scales/ZP only if configured, e.g., `apply_scales_in_buffer_b`); batched matmul uses same per-batch pointer logic (`B_ptr_shift_b`, `get_data_B_batch_off`) and `bcast_B_desc`. M1 policy scope excludes batch>1, runtime dims, bias/post-ops/scales/ZP from the *new* enablement domain.
8. **Lifecycle?** Scratchpad memory granted per execution (`ctx.get_scratchpad_grantor()`), bound into `brg_matmul_exec_ctx_t` (`1719–1743`), written/read inside `parallel` and discarded after execute; not persistent across executions and no hidden global cache.
9. **Per-thread allocation?** Yes: `nthr * buffer_b_per_thread_sz` booked (`utils.cpp:3098–3100`); thread `ithr` owns `[ithr*size, (ithr+1)*size)` (`2249–2252`); no cross-thread sharing.
10. **Repeated per execution/M-block/K/N?** Per execution; copy call happens for each `(mc, nc)` chunk and each `(nb, kb)` when `mb == m_start` (`797–800`). With `M_chunk_size=1` (AVX2 f32 heuristic always passes `m_chunks=1`, `utils.cpp:1509–1510`), each M block is its own chunk; total copy bytes ≈ `M_chunks * K * ceil(N/64)*64 * 4` (software-counted; see E).
11. **Reusable copied data?** Within one chunk: copied B is reused for all `mb` blocks of that chunk (`mb==m_start` guards copy; `mb` loop runs inside) — this is why larger `M_chunk_size` could reduce copies, but AVX2 heuristic sets `M_chunk_size=1` and our ablation shows `M_chunk_size>1` does not help (G/E). Across consecutive chunks, `skip_copy_b` only skips if same `nb`/`kc`/batch and `kc_prev` resets per chunk, so in practice no reuse across M chunks; each execute re-copies.
12. **Cross-thread sharing risks?** Buffer is per-thread scratchpad; no sharing. `B` source is read-only; N panels may share source cache lines at unaligned row boundaries but that is read-only coherence traffic, not correctness.
13. **Bound with scratchpad capacity?** Yes: booking size is exactly `nthr * buffer_b_per_thread_sz`; changing `use_buffer_b` changes both `buffer_b_per_thread_sz` (via `LDB/wei_n_blk`, `K_blk/N_blk`) and booked scratchpad; `init_aux_values` and `init_scratchpad` ordering must remain consistent.
14. **Does disabling/changing it change JIT input assumptions?** Yes: `use_buffer_b` affects `wei_n_blk` rounding, `LDB` passed to `brgemm_desc_init`, `LDB2`, copy kernel creation, scratchpad, and `get_buf_B` vs direct pointer. With buffer, kernel sees compact `[K_blk rows x LDB=64]` panels; without buffer, kernel sees plain B with `LDB = md stride` (e.g., 4104) and reads directly.

### C.2 B-buffer condition matrix (actual v3.14.2 AVX2 f32 focus)

| Case | `use_buffer_b` | Reason / notes |
|---|---|---|
| Plain `ab`, f32, AVX2, `N>=128 && is_pow2(N)` | **true** | existing performance heuristic (`big_LDB && is_pow2`) |
| Plain `ab`, f32, AVX2, `N>64 && N%8!=0` | **true** | `is_avx2_simd_tail` (tail safety/perf) |
| Plain `ab`, f32, AVX2, non-pow2, `N%8==0`, large N (e.g., 3072/4104/6144) | **false** (before M2) | direct plain-B path; main M1 target gap |
| Plain `ab`, f32, AVX2, small N (64/128/256/768/1000) | **false** except pow2 `>=128` (128/256/512/1024...) | direct/tail heuristic; copy overhead can hurt small N |
| GEMV (`M==1` or `N==1`, f32 AVX2) | **false** | `if (bgmmc.is_gemv) return false` (`hpp:383`); separate BRGEMV path |
| Transposed `ba`/`acb`/`adbc` | **true** | requires transpose layout conversion; copy-B transposed kernel |
| Batched `acbd` | **true** | layout conversion/copy |
| Prepacked blocked `any` (wei tag `BA16a64b`/`aCB16b64c` etc.) | **false** | kernel consumes blocked layout with `LDB=wei_n_blk`; no per-execute copy |
| f32 AVX-512 / AMX | existing rules (AVX-512 `avx512_core`; AMX `IMPLICATION(!vnni_downconvert,!blocked_B)||sparse`) | untouched by M1; note upstream main #6671 extends AVX-512 only |
| Runtime N | **true** | forced |
| Bias / post-ops / scales / ZP | no effect on `use_buffer_b` for plain f32 AVX2, but M1 policy guard excludes them | M2 test matrix must verify unaffected or keep excluded |
| K aligned vs unaligned | allowed with copy (K blocks + K_tail) and direct; policy guard initially requires `K>=2048`, includes K tails in M2 tests | copy kernel copies exact `k_iters`; BRGEMM K-tail kernel handles remainder |
| Single vs multi-thread | Buffer is always per-thread; copy calls per thread; total copy volume independent of thread count for `M_chunks=1`, distributed over threads | no cross-thread buffer race |
| Batched MatMul | B batch offsets/broadcast logic unchanged; not in new policy domain | existing copy path already handles batch |

### C.3 Conclusions

- **Must copy:** transposed/acbd/adbc, runtime N, scales/ZP/dtype-decomposition/AMX conditions, AVX2 f32 N%8!=0 SIMD tail.
- **Safely bypassed today:** plain ab f32 AVX2 large/regular shapes where kernel reads plain B directly with LDB=row stride; GEMV uses its own kernel; blocked prepacked B consumed natively.
- **Can reduce/add copies:** for plain ab f32 AVX2 non-pow2 large N (`N%8==0`), current direct read is slower than compact copy (see G); extending the policy is the M1 recommendation. Reducing repeated copies across M chunks was tested (`M_chunk_size` override) and did not yield reliable gain (see G).
- **Unconfirmed/out of scope:** AVX-512/AMX behavior (upstream #6671 covers AVX-512); batched/bias/post-ops/runtime dims with the new domain; non-AVX2 CPUs; exact microarchitectural cause of direct-B stride cliff (attributed to large-stride/cache/TLB/layout sensitivity, not proven with hardware counters because PMU unavailable).

---

## D. Blocking heuristic actual execution mechanism

For AVX2 f32 GEMM (`compute_blocking_heuristic` line 1890: `is_avx2_f32 = bm_conf_utils.is_f32() && bgmmc.isa == avx2`), `compute_blocking_heuristic_avx2_f32` (`utils.cpp:1446–1522`) does:

1. `maybe_swap_mn_params` (`1117–1124`) only for GEMV swap strategies; for regular GEMM `matmul_` is unchanged.
2. `max_m_blk = min(need_large_m_blk?512:256, M)` (`1460–1461`; `need_large_m_blk` only GEMV+AVX512); **256 is the AVX2 maximum M block**. `min_m_blk = min(32, M)` (`1462`).
3. `n_blk = bgmmc.N_blk` (`1464`) — initially `wei_n_blk = get_default_n_block(wei_tag)` (`2396`): 64 for plain/blocked 64n, 48/32/16 for corresponding blocked tags, 1 for GEMV.
4. `n_chunks = div_up(N, n_blk)`, `max_n_chunks = use_buffer_a ? 16 : 1`, `n_chunks_start = min(max_n_chunks, n_chunks)` (`1465–1468`).
5. `k_blk = min(K, 1024)` (`1470–1471`), `brgemm_batch_size=1` (`1472`), `start_nthr_k=1` (`1474`, no AVX2 K-split in this heuristic).
6. Low-parallelism adjustment (`1478–1490`): `req_additional_parallel = nthr / (batch*n_chunks)`; if >1, reduce `min_m_blk` via `saturate(min(16,max_m_blk), max_m_blk, M/req_additional_parallel)`; if transposed A and K>=4096, adjust `min_m_blk`.
7. Low parallel work reduction of `n_blk` only for batched shapes (`1492–1502`): `low_parallel_work = max_parallel % nthr !=0 && max_parallel/nthr < 2`; for 2D (`batch_ndims==0`) `IMPLICATION(n_chunks==1,batch_ndims>0)` is false, so 2D `n_blk` stays 64.
8. Grid search (`1505–1517`): `nthr_k=1`; `n_chunk_size` from `n_chunks_start` down to 1; `m_blk` from `max_m_blk` down to `min_m_blk`; each candidate calls `update_params(1, m_blk, n_chunk_size, n_blk, 1, k_blk, nthr_k)` (`964–976`) and `get_imbalance()` (`986–1016`): average of five disbalances — parallel work modulo threads (`calculate_spatial_disbalance` `978–984`), M tail imbalance, N chunk block imbalance, thread allocation when `cur_nthr*nthr_k != nthr`, and K disbalance. First candidate with strictly lower imbalance wins (iteration order biases toward larger m_blk/n_chunk_size on ties).
9. `maybe_unswap_mn_blocking` (no-op for GEMM), return; `compute_blocking_heuristic` calls `best_blocking.update_configuration(bgmmc)` (`1901`): sets `M_blk`, `M_chunk_size` (always `m_chunks` passed as 1), `N_blk`, `N_chunk_size`, `K_blk` (rounded to `required_k_granularity`), `brgemm_batch_size`, `nthr_k`, `use_buffer_c`, `LDA`.

Then downstream: `M/N/K_tail` (`2614–2621`), `LDB = get_actual_LDB()` (`2623`), `LDC/LDD` (`2629–2637`), `init_aux_values` (`2644`: chunks/num blocks, buffer B layout sizes, buffer C, strides).

Diagnostic configuration evidence (`evidence/m1/diag_baseline_p8.txt`, `diag_policy_p8.txt`, P8):

| shape | M_blk/N_blk/K_blk | M_chunks/N_chunks/K_chunks | use_buffer_b | LDB | buffer_b per thread / total | copy calls / bytes (software) |
|---|---|---:|---:|---:|---:|---:|
| 32x4096:4096x4104 baseline | 32/64/1024 | 1/65/4 | 0 | 4104 | 16,809,984 B / 134,479,872 B computed (not booked) | 0 / 0 |
| 32x4096:4096x4104 policy | 32/64/1024 | 1/65/4 | 1 | 64 | 262,144 B / 2,097,152 B booked | 260 / 68,157,440 B |
| 8x4096:4096x4104 policy | 8/64/1024 | 1/65/4 | 1 | 64 | 262,144 / 2,097,152 | 260 / 68,157,440 |
| 128x4096:4096x4104 policy | 128/64/1024 | 1/65/4 | 1 | 64 | 262,144 / 2,097,152 | 260 / 68,157,440 |
| 32x4096:4096x4096 baseline | 32/64/1024 | 1/64/4 | 1 | 64 | 262,144 / 2,097,152 | 256 / 67,108,864 |
| 512x512:512x512 baseline | 256/64/512 | 2/8/1 | 1 | 64 | 131,072 / 1,048,576 | 16 / 2,097,152 |
| 1024x1024 baseline | 256/64/1024 | 4/16/1 | 1 | 64 | 262,144 / 2,097,152 | 64 / 16,777,216 |
| 4096x4096 baseline | 256/64/1024 | 16/4/4 (N_chunk_size=16) | 1 | 64 | 262,144 / 2,097,152 | 4096 / 1,073,741,824 (16×B) |

**Blocking sensitivity (C3)** — `evidence/m1/blocking_sensitivity.csv` (P8, 3 own-process reps, policy copy on where applicable; noisy but directional):
- `32x4096:4096x4104`: policy default (M_blk=32) 2.60 ms; M_blk=8 3.74 ms, M_blk=16 3.05 ms (copy repeated per M chunk + more work units); M_blk=64 clamps to 32. N_blk=32 2.38, N_blk=16 2.52; K_blk=256 2.50, 512 2.53, 2048 2.82. Default N_blk=64/K_blk=1024 is not suboptimal beyond noise; M_blk=M is best.
- `128x4096:4096x4104`: default 6.4–8.4 ms (noise); M_blk=64 6.73, M_blk=16 9.41, M_blk=8 12.82; N_blk=32 6.49, N_blk=16 6.69; K_blk=512 6.67, 256 6.89, 2048 6.95. Smaller M_blk clearly repeats B copies and loses; N/K changes are within noise.
- `32x4096:4096x4096`: default 2.76; N_blk=32 3.01, N_blk=16 3.48 (worse); K_blk 256/512/2048 2.62–2.70; M_blk<32 worse. Default heuristic near-optimal once buffer is used.
- `M_chunk_size` sweep (`evidence/m1/summary_mchunk.txt`): setting `M_chunk_size=2/4` to reuse copied B across multiple M blocks mostly regresses: 128x128 0.74x/0.43x, 1024² 0.97x/0.94x, 2048² 0.98x/0.54x, 4096² 0.99x/0.97x, 1000² 0.90x/0.99x, 1023x1025 0.83x/0.77x, 512² 1.00x/0.96x. It reduces parallel work granularity; no reliable gain.

**Conclusion for D:** existing AVX2 f32 blocking heuristic is adequate when copy is enabled; M1 evidence does **not** support changing blocking parameters (Scheme C), and B-copy reuse via `M_chunk_size` (Scheme B) regresses or is neutral on this host. The remaining real gap is the buffer-policy boundary (Scheme A).

---

## E. B-buffer data movement analysis

**Separate quantities (not hardware PMU):**

1. **Theoretical (source formula):** `buffer_b_per_thread_sz = 4 * rnd_up(N_blk,LDB) * rnd_up(K_blk,16) * brgemm_batch_size * K_chunk_size`. For AVX2 f32, `vnni=1`, `wei_k_blk=16`, typical `N_blk=64`, `LDB=64`, `K_blk=1024`, `batch=1`, `K_chunk_size=1` → 262,144 B/thread (256 KiB); 8 threads = 2,097,152 B (2 MiB) booked for `key_brgemm_primitive_buffer_b`; plus batch-element buffer (`nthr*16*sizeof(brgemm_batch_element_t)`). Total scratchpad is dominated by buffer_b for these shapes and is fixed by K_blk/N_blk, not by M.
2. **Software-instrumented counts** (isolated diagnostic DLL; `ONEDNN_M1_DIAG=1`): copy kernel invocations, copied K-rows, and bytes = `k_iters * wei_n_blk * tr_b_dt_sz` per call, per-thread arrays accumulated by `ithr`; BRGEMM calls (`execute_brgemm` invocations) and batch sizes. These are exact kernel-level software counts (padded B bytes), **not** DRAM/cache traffic.
3. **Hardware PMU:** unavailable on this host (no WSL distro/perf, ETW/xperf requires elevation). No cycles, IPC, cache-miss, or DRAM counters are reported or fabricated.

**Observed copy accounting (`diag_baseline_p8.txt`, `diag_policy_p8.txt`):**
- With `N_chunks=65` (N=4104, N_tail=8) and `K_chunks=4`: 260 copy calls across 8 threads; rows 266,240 = 65×64 blocks × K(4096) padded rows? Actually `260 calls × 1024 rows = 266,240`; copied bytes = 260 × 1024 × 64 × 4 = 68,157,440 B = K(4096) × padded N(4160) × 4, compared with unpadded B `4096×4104×4 = 67,240,000 B`; overhead from tail padding = 1.36%.
- For `M<=256` target shapes with `M_blk=M`, `M_chunks=1`, so B is copied exactly **once per execution** across disjoint N panels/threads; `copy_threads=8` at P8; each thread copies roughly its assigned N blocks; no cross-thread shared buffer.
- For large shapes baseline already has `use_buffer_b=1` and repeated copies: 4096² has `M_chunks=16` and copies 1,073,741,824 B (16× the 67 MB weights) though scratchpad is only 2 MiB per primitive execution; 1024² copies 16.8 MB (4×); 512² copies 2 MB (2×). These are software copy bytes, not DRAM traffic; source B read + buffer write/read may hit L2/L3/DRAM depending on block size/scheduling.
- Cold/warm cache probe (`cache_state.txt`, P8): 128x128 cold/warm min ratio ≈1.9x (small B fits cache, overhead/cache-state sensitive); 512² ≈1.3x; 32x4096x4104 baseline cold min 2.61–2.70 ms vs warm min 2.13–2.20 ms on two reps (rep3 noisy 4.5–4.8), policy cold min 2.46–2.69 vs warm 2.13–2.39; 32x3072 baseline cold 4.13–4.43 vs policy cold 1.64–1.77. Thus copy-B gains are not a warm-cache artifact; the direct path remains slower in cold-min tests, especially N=3072/4104.

**Per-execution copy behavior:** one fill of the per-thread buffer per `(mb==m_start, nb, kb)`; `compute_kernel` reads the compact panel repeatedly for M blocks in the same chunk; the kernel's B loads become contiguous row stride `LDB=64` (256 B rows, 64-float panels) instead of the original `LDB=N` stride (e.g., 4104 floats = 16,416 B). Hardware cache/TLB/stride interaction is the inferred mechanism (direct path's performance is strongly N/stride- and allocation-sensitive, e.g., direct `32x4096:4096x4104` observed 2.38–5.12 ms across P8 processes while copy path 2.20–2.38 ms); without PMU we do not claim a specific miss counter.

---

## F. Plain vs prepacked fair comparison

Tool: `tools/project05/m1_probe` (`lifecycle` mode), baseline DLL, P8 pinned, 3 independent processes, median shown (`summary_lifecycle.txt`, raw `lifecycle_probe_p8_raw.txt`). Timed quantities include allocation? No: times reported are wall-clock around primitive creation (JIT included), reorder creation/execution, and execution min/avg (one warmup then 10–200 iterations depending on shape). Weight fill/allocation excluded for both paths (data is resident before timing); prepack reorder is charged explicitly.

| shape | plain create cold ms | plain exec min ms | prepack create cold ms | reorder create cold ms | reorder exec ms | prepacked exec min ms | exec gap plain/prepacked |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8x4096:4096x4104 | 0.855 | 1.431 | 0.582 | 0.168 | 7.394 | 1.133 | 1.26x |
| 32x4096:4096x4104 | 0.810 | 2.440 | 0.630 | 0.178 | 7.129 | 1.779 | 1.37x |
| 32x4096:4096x4096 | 0.841 | 2.140 | 0.568 | 0.181 | 6.620 | 1.684 | 1.27x |
| 128x4096:4096x4104 | 0.817 | 8.062 | 0.673 | 0.187 | 7.512 | 5.204 | 1.55x |
| 128x4096:4096x4096 | 0.806 | 5.311 | 0.574 | 0.183 | 6.622 | 4.821 | 1.10x |
| 128x128:128x128 | 0.692 | 0.006 | 0.570 | 0.220 | 0.031 | 0.008 | 0.76x (noise/overhead dominated) |
| 512x512:512x512 | 0.721 | 0.237 | 0.580 | 0.196 | 0.182 | 0.225 | 1.05x |
| 1000x1000:1000x1000 | 0.737 | 1.913 | 0.601 | 0.216 | 0.297 | 2.122 | 0.90x |
| 4096x4096:4096x4096 | 0.942 | 164.649 | 0.671 | 0.169 | 6.741 | 160.131 | 1.03x |

- Primitive cold creation ~0.57–0.94 ms (includes JIT kernel generation); cached creation ~7–38 µs from M0/probe; reorder primitive creation ~0.17–0.22 ms; weight prepack execution for 67 MB weights ~6.6–7.5 ms (read+write, one-time; benchdnn `wtag=any` performs this outside its timed execution loop).
- Fair total-cost model (from `M1REUSE`, `reuse` = number of executions with same weights):
  - plain: `plain_create + R * plain_exec`
  - prepacked reused: `prepack_create + reorder_create + reorder_exec + R * prepacked_exec`
  - prepacked weights changing every execution: `prepack_create + reorder_create + R*(reorder_exec + prepacked_exec)`
- Examples: `8x4096:4096x4104` plain total 2.27 ms (R=1), 15.1 ms (R=10), 143.9 ms (R=100) vs prepacked 9.62 / 18.9 / 111.8 ms → plain is cheaper for one-shot and 10 uses, prepacked wins around ~25+ reuses. `32x4096:4096x4104`: plain 3.22 / 24.9 / 242.1 ms vs prepacked 9.86 / 28.1 / 211.0 ms (breakeven ~15–20). `128x4096:4096x4104`: plain 8.59–8.86 / 78.6–81.4 / 778–807 ms vs prepacked 13.58 / 60.4 / 528.8 ms → plain cheaper for R=1, prepacked wins from ~3 uses (exec gap ~2.86 ms vs one-time reorder ~7.5 ms + creation difference).
- Interpretation: prepacked blocked (`any`) is a **reference upper bound for execution**, not a mandatory target; removing prepack from the comparison would be unfair. The real gap for plain weights is significant for one-shot/changing weights and for reuse counts below the prepack amortization point. Enabling copy-B on the plain path reduces per-execution cost without charging a persistent prepack; scratchpad copy is per-execution work already included in plain execution timing.
- M1 policy prototype on 32x4096:4096x4104 converges toward the prepacked execution (policy ~2.31 ms vs prepacked probe ~1.78 ms still a gap, but better than baseline median 4.17 ms / wide range; see G). Not all gap is removable: blocked prepacked layout is produced once outside timing and can use different kernel layout `LDB=64`/packed tag for all M; copy path still pays source B read + copy + buffer read every execute.

---

## G. Ablation experiments and actual performance evidence

### G.1 Direct-vs-copy controlled sweep (C4 isolation of B-buffer strategy)

Forced modes in diagnostic DLL: `COPYB_MODE=off` (direct for N%8==0) vs `on` (copy for all eligible); P8, f32 ab/ab/ab, 3 reps, `summary_copy_decision.txt` (baseline = direct, candidate = copy; note this test changes only buffer use with same heuristic path, although `LDB`/tail handling follow automatically):

| shape (M=32, K=4096 unless noted) | direct ms | copy ms | copy speedup |
|---|---:|---:|---:|
| N=128 | 0.0677 | 0.0851 | 0.80x |
| N=256 | 0.0882 | 0.1097 | 0.80x |
| N=512 | 0.2064 | 0.1815 | 1.14x |
| N=768 | 0.3245 | 0.3702 | 0.88x |
| N=1000 | 0.3163 | 0.3596 | 0.88x |
| N=1024 | 0.7061 | 0.3842 | 1.84x |
| N=1536 | 0.6997 | 0.5425 | 1.29x |
| N=2048 | 1.7934 | 0.8319 | 2.16x |
| N=2056 | 0.8776 | 0.9046 | 0.97x |
| N=2304 | 1.1257 | 0.8823 | 1.28x |
| N=2560 | 2.2171 | 1.0188 | 2.18x |
| N=3072 | 3.8697 | 1.4105 | 2.74x |
| N=4096 | 8.0256 | 2.2829 | 3.52x |
| N=4104 | 3.7726 | 2.3713 | 1.59x |
| N=4160 | 3.9460 | 2.0213 | 1.95x |
| N=5120 | 7.8869 | 2.5845 | 3.05x |
| N=6144 | 12.0774 | 3.2289 | 3.74x |
| N=8192 | 30.8465 | 4.7553 | 6.49x |
| N=8200 | 5.0617 | 4.8622 | 1.04x |
| N=10240 | 17.1078 | 5.9413 | 2.88x |
| K=512,N=4104 | 0.1678 | 0.1746 | 0.96x |
| K=1024,N=4104 | 0.3576 | 0.3680 | 0.97x |
| K=2048,N=4104 | 0.8656 | 0.7856 | 1.10x |
| K=8192,N=4104 | 11.3605 | 5.3332 | 2.13x |

This isolates the buffer decision: copy is not universally better (small N, N=768/1000, N=2056 outlier, small K where B is small/cheap); copy strongly wins on large non-pow2 N (>=2304) and K>=2048. The baseline policy already copies pow2 N, so the uncaptured domain is non-pow2 N%8==0 large B.

### G.2 Forced-copy-on vs baseline across broader shapes (`summary_bpolicy.txt`)

`copyon` forces copy for all eligible plain f32 AVX2; baseline uses original policy. Highlights (P8, 3 reps, median min):
- wins: `8x4096:4096x4104` 1.326x, `32x4096:4096x4104` 1.616x, `4112` 1.690x, `4160` 1.921x, `64x4096:4096x4104` 1.530x, `128x4096:4096x4104` 1.363x; `32x4096:4096x3072` 2.73x (map run), `6144` 2.81x; `32x2048:2048x4104` 1.13x.
- losses from unguarded forcing on small shapes: `64x64` 0.857x, `64x256:256x64` 0.803x, `127x129:129x63` 0.873x, `128x128` 0.961x, `33x65:65x17` 0.941x; `N=2056` ~0.98–0.95x. This is why the policy needs a narrow guard rather than `use_buffer_b=true` for all plain f32.
- unchanged pow2 shapes stay ~1.0 within noise; `M>256` repeats copies (e.g., 512x4096x4104 1.08x in one map run, 0.99x in 5-pair final run because guard excludes M>256 and sequential noise; not included in M1 domain).

### G.3 Final policy prototype — interleaved paired A/B (`summary_m1_ab.txt`, 5 pairs, alternating order, P8)

Guard prototype: `M>1 && M<=256 && N>=2304 && K>=2048 && N%8==0 && !is_pow2(N) && !use_buffer_b` (inside `use_buffer_b` replacement path; final M2 design adds post-heuristic `M_chunks==1` and attr/plain-tag guards). Controls and boundary shapes are listed to show no unintended changes.

| shape | base median ms (range) | policy median ms (range) | paired speedup median (range) |
|---|---:|---:|---:|
| 2x4096:4096x4104 | 1.594 (1.530–1.626) | 1.205 (1.190–1.221) | 1.310x (1.266–1.358) |
| 8x4096:4096x4104 | 1.876 (1.501–2.408) | 1.359 (1.272–1.518) | 1.304x (1.086–1.892) |
| 32x4096:4096x4104 | 4.172 (2.380–5.117) | 2.311 (2.199–2.377) | 1.897x (1.001–2.327) |
| 32x4096:4096x4112 | 3.731 (2.634–4.587) | 2.207 (2.082–2.290) | 1.675x (1.193–2.038) |
| 32x4096:4096x4160 | 4.133 (3.086–4.795) | 2.005 (1.971–2.173) | 2.062x (1.509–2.207) |
| 32x4096:4096x3072 | 4.032 (3.824–5.632) | 1.392 (1.343–1.428) | 2.969x (2.679–3.961) |
| 32x4096:4096x6144 | 9.400 (7.739–13.452) | 3.290 (3.241–3.404) | 2.857x (2.299–3.952) |
| 64x4096:4096x4104 | 5.891 (5.418–6.721) | 3.790 (3.678–3.908) | 1.550x (1.430–1.720) |
| 128x4096:4096x4104 | 9.227 (8.928–9.459) | 6.534 (6.414–6.610) | 1.401x (1.366–1.475) |
| 256x4096:4096x4104 | 15.417 (15.137–15.905) | 13.953 (13.139–14.307) | 1.113x (1.076–1.152) |
| 32x2048:2048x4104 | 0.905 (0.864–0.940) | 0.790 (0.757–0.846) | 1.142x (1.091–1.190) |
| 32x4096:4096x2304 | 1.468 (1.352–1.494) | 1.014 (0.977–1.040) | 1.438x (1.383–1.511) |
| 32x4096:4096x2056 (excluded) | 0.943 (0.890–1.004) | 0.905 (0.867–0.983) | 1.017x (0.994–1.159) |
| 32x4096:4096x1000 (excluded) | 0.341 (0.337–0.350) | 0.339 (0.333–0.344) | 1.015x (0.990–1.018) |
| 32x4096:4096x1024 (pow2 existing) | 0.395 (0.391–0.416) | 0.395 (0.387–0.400) | 1.010x (0.987–1.042) |
| 32x4096:4096x1536 (excluded) | 0.666 (0.650–0.679) | 0.668 (0.652–0.676) | 0.997x (0.977–1.011) |
| 32x2048:2048x2056 (excluded) | 0.417 (0.415–0.448) | 0.414 (0.407–0.425) | 1.015x (0.994–1.054) |
| 7x13:13x9 | 0.0009 (0.0009–0.0009) | 0.0009 (0.0008–0.0009) | 1.000x (1.000–1.125) |
| 64x64:64x64 | 0.0027 (0.0026–0.0028) | 0.0027 (0.0026–0.0028) | 1.000x (0.963–1.038) |
| 127x129:129x63 | 0.0048 (0.0046–0.0049) | 0.0048 (0.0047–0.0049) | 0.980x (0.979–1.021) |
| 128x128:128x128 | 0.0081 (0.0079–0.0082) | 0.0079 (0.0076–0.0080) | 1.038x (1.013–1.040) |
| 257x513:513x257 | 0.0940 (0.0913–0.0997) | 0.0938 (0.0898–0.0965) | 1.002x (0.972–1.063) |
| 512x512:512x512 | 0.3100 (0.2930–0.3171) | 0.3088 (0.3048–0.3101) | 1.015x (0.946–1.038) |
| 1000x1000:1000x1000 | 2.396 (2.300–2.512) | 2.411 (2.291–2.496) | 1.004x (0.960–1.055) |
| 1023x1025:1025x769 | 1.943 (1.860–1.961) | 1.889 (1.873–1.952) | 1.005x (0.988–1.029) |
| 1024x1024:1024x1024 | 2.554 (2.398–2.587) | 2.472 (2.388–2.504) | 1.036x (0.973–1.046) |

- Direct-path baseline variance is large on the strongest target shapes (`32x4104` base range 2.38–5.12 ms vs policy 2.20–2.38 ms); the paired median win 1.9x and the much tighter policy range are both mechanism evidence. Even the worst paired ratio (~1.00) is no regression; most pairs show 1.3–3x.
- Excluded/control shapes are statistically unchanged (within ~±3–5% noise); no systematic regression. `N=2056` exclusion avoids the ~3–5% copy regression measured in sequential/forced sweeps.
- Boundary K/N map (`summary_bpolicy_map.txt`, `summary_boundary.txt`, `summary_copy_decision.txt`): M=2..256 all win for N=4104/K=4096 (1.27–1.51x forced-run; 1.11–1.90x paired policy); K=2048,N=4104 wins ~1.1x; K=1024 loses ~3% and is excluded by K>=2048; N=2304/2560/2816 win 1.28–2.18x; N=1536 also wins ~1.19–1.29x in forced runs but is conservatively excluded by N>=2304 to stay away from the N=2056 anomaly and because its B is smaller; M>256 excluded from M1 domain (measured copy gains ~7–9% at M=512/1024 in forced map but repeats copy per M chunk).
- Thread-configuration check (`summary_policy_threads.txt`, preliminary 3-rep sequential, noisy): 32x3072 policy wins 2.95x at 1t, 2.64x P8, 2.12x ALL24; 32x4104 ALL24 1.50x, 1t 1.03x; 128x4104 ALL24 1.57x, P8 ~1.03–1.40x depending pair baseline; 2056 excluded; unchanged controls ~noise. Policy is orthogonal to thread count; M2 will run full 1t/P8/ALL24 paired matrix.

### G.4 Factor-by-factor ablation summary

| Factor varied | Isolation method | Result |
|---|---|---|
| B-buffer strategy | `COPYB_MODE=off/on` and policy guard; same heuristic otherwise | dominant effect: 1.3–3x on target non-pow2 large N; small N can lose ~10–20% if unguarded; policy guard matches copy-on on target and baseline on excluded/controls |
| Blocking policy | `MBLK/NBLK/KBLK` overrides + `MCHUNK` | default near-optimal; smaller M_blk repeats copy and slows; N_blk=32/16 mostly neutral/worse; K_blk changes within noise; M_chunk_size>1 regresses/neutral — no independent win |
| Thread count | M0 sweep + controlled P4/P8/P16/E8/MIX16/ALL24 | P8 best; E cores ~2.3–2.6x slower; SMT adds no compute throughput; equal partition across logical CPUs causes stragglers; small shapes prefer 4–8 threads unpinned; no thread policy implemented |
| Weight layout | M0 `ab` vs `any` + m1_probe lifecycle; prepack cost charged | prepacked execution 1.1–1.55x faster on small-M irregular; prepack reorder ~6.6–7.5 ms for 67 MB; plain cheaper for one-shot/short reuse; copy policy narrows plain execution gap without persistent prepack |
| Cache cold/warm | m1_probe `cache` mode with 64 MB flush between timed executions | small shape cold/warm ~1.9x (cache/overhead sensitive); large target direct still slower cold; policy gain persists cold/warm; not a cache-warmth artifact |

---

## H. Thread-count candidate validation (secondary direction)

Controlled sweep on baseline DLL (P8/P4/P16/E8/MIX16 masks, `summary_thread_cause.txt`, P8-equivalent thread counts; M0 full data in `perf_small_threads.csv` / `perf_small_unpinned.csv`):

| shape | 1t ms | P4 ms | P8 ms | P16 ms (8P+SMT) | E8 ms | MIX16 ms (8P+8E) | ALL24 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64x64:64x64 | 0.0041 | 0.0024 | 0.0025 | 0.0036 | 0.0054 | 0.0027 | 0.0039 |
| 128x128:128x128 | 0.0284 | 0.0100 | 0.0070 | 0.0093 | 0.0164 | 0.0108 | 0.0117 |
| 257x513:513x257 | 0.4604 | 0.1333 | 0.0868 | 0.1026 | 0.2473 | 0.1338 | 0.1140 |
| 512x512:512x512 | 1.7789 | 0.5146 | 0.2862 | 0.3071 | 0.7400 | 0.4020 | 0.2979 |

- **Thread count vs core type:** E8 is 2.34–2.85x slower than P8 on the same thread count; MIX16 (8 P + 8 E) is 1.4–1.54x slower than P8 on 128/257/512 despite 16 threads, because equal `balance211` work split leaves slow E-core chunks on the critical path. P16 (8 P physical + 8 SMT siblings) is slower than P8 (e.g., 128² 9.3 vs 7.0 µs; 512² 0.307 vs 0.286 ms): SMT adds barrier/contention without throughput gain for compute-bound GEMM.
- **ALL24 vs MIX16:** ALL24 is faster than MIX16 on 128/257/512 (e.g., 512² 0.298 vs 0.402 ms) because splitting the same work over 24 logical threads reduces the per-thread chunk assigned to slow E cores, even though adding SMT siblings does not add P-core compute throughput; but ALL24 remains slower than pinned P8 because E/SMT stragglers + OpenMP/vcomp barrier/wake-up overhead still dominate the critical path (128² 11.7 vs 7.0 µs; 64x64 3.9 vs 2.5 µs; 257x513 114 vs 86.8 µs; 512² 0.298 vs 0.286 ms).
- **Thread-count scheduling/overhead:** source: `bgmmc.nthr = dnnl_get_max_threads()` (24), equal `balance211` partition over chunks (no core-class weighting), OpenMP runtime vcomp 2.0 without OMP affinity placement; `prefer_single_thread_avx2_f32` is binary 1-vs-unchanged. M0 unpinned sweep (`U1..U24`): 4–8 threads beat 24 on 64x64..128x128 (e.g., 127x129x63 4.4 µs at 8t vs 9.0 µs at 24t) while 257x513 needs more threads (24t 112.6 µs vs 8t 146.6 µs unpinned). This confirms a work-aware intermediate thread count could help small/medium shapes, but it is not implemented in M1; it cannot fix E/SMT stragglers on large compute-bound shapes without topology/affinity policy, which conflicts with upstream issue #1844 stance and is deferred (M0 candidate 2/3). The primary M1 policy is independent of thread count; M2 will keep threads fixed per config in acceptance tests.

---

## I. Upstream duplicate/compatibility re-check

Fixed baseline remains `v3.14.2` (`4db284662a37cf46401655b5ee99391d9de52c00`). Upstream `main` fetched on 2026-12-17: `93ab4fc1481648e02e7f88f7aeea087e360ec539` (2026-12-14). Details in `evidence/m1/upstream_check_m1.txt`.

- **PR #6671** — `cpu: x64: matmul: copy large plain f32 weights to reduce B traffic`, merged 2026-12-04; main commit `9365ff24a734015ad8f0af2602e92254ad803185` (2026-11-27); backports **#6717** (rls-v3.14) and **#6718** (rls-v3.15). Link: https://github.com/uxlfoundation/oneDNN/pull/6671. Its code adds `tune_b_traffic` inside `compute_blocking_heuristic_avx512()` (`main utils.cpp:1418`) requiring `bgmmc.isa == avx512_core`, plain `ab`, `batch==1`, static dims, **`M in [64,1024]`**, `N>256`, `K>=16`, `!use_buffer_a`, no K-partitioning, and weights > `4*L2`; it sets `use_buffer_b=true` regardless of N pow2 and chooses M chunks/N_blk by a B/A traffic cost model. Its commit message notes “Below M=64 copying B does not pay off” on AVX-512.
- **Main AVX2 path verified unchanged:** `use_buffer_b()` AVX2 branch (`main hpp:443–444` and following lines) still has `is_avx2_f32`, `big_LDB = N>=128`, `is_pow2`/SIMD-tail rules; `compute_blocking_heuristic_avx2_f32` has no B-traffic/use_buffer_b branch; `prefer_single_thread_avx2_f32` at main `utils.cpp:1941`.
- **Overlap assessment:** conceptual overlap exists (both copy large plain f32 weights to reduce B traffic), but upstream #6671 does not affect AVX2 CPUs and excludes `M<64`; our M1 target is AVX2-only, non-pow2 large N, `M in (1,256]` (including small-M 2..63), with a shape guard and no blocking search change. On an AVX2-only host (this machine) #6671 is a no-op; our M1 policy is complementary and independently valuable. Before M2 implementation, re-fetch main and monitor #6671 family for AVX2 extension; keep scope to avx2 and do not touch AVX-512 path.
- **PR #5894** — transposed-A IR GEMV, merged 2026-10-30 (`9fbec53146`, main `brgemv_ir.cpp` has transposed A). Not in v3.14.2; GEMV optimization remains rejected as duplicate.
- **Small-shape thread limit:** main commit `6a2fe87fec` (PR #6177; backport #6316 in rls-v3.14) is the binary heuristic already present at tag (`prefer_single_thread_avx2_f32` `utils.cpp:1640`); no intermediate-thread-count change on main. Open PRs #6588/#6589/#6591/#6592 (IR GEMV gap closure) from M0 check remain unrelated to B-buffer policy; issue #1844 keeps core-type selection out of library scope.
- No upstream test thresholds were modified; no public API/config changes planned.

---

## J. Final recommended optimization scheme

**Recommended primary scheme: AVX2 FP32 plain-weight large/irregular-N B-buffer policy extension (Scheme A: safe refinement of B-buffer usage policy).**

- In one sentence: for plain `ab` f32 AVX2 GEMM on static 2D batch-1 shapes with a single M chunk (`M in (1,256]`), large non-pow2 `N>=2304` and `K>=2048` with `N%8==0`, enable the existing `copy_b` to the per-thread B buffer (as the kernel already does for pow2/tail cases), because direct plain-B traversal is 1.3–3.0x slower while copy adds a bounded one-pass scratchpad fill; leave every other path unchanged.
- Why this is selected over alternatives:
  - **Scheme B (reduce repeated copy / reuse):** M_chunk_size ablation showed no reliable gain and regressions on small/medium shapes; the repeat-copy issue mainly affects already-copy-enabled large shapes where the measured baseline is near compute peak; not selected as primary (and large-shape reuse overlaps conceptually with upstream #6671's M-chunk cost model).
  - **Scheme C (blocking heuristic change):** sensitivity sweep showed existing AVX2 f32 heuristic already chooses near-best M_blk/N_blk/K_blk once copy is enabled; no independent evidence for a new blocking search; avoid complexity/risk.
  - **Scheme D (adaptive thread count):** real measured effect on small/medium shapes and E/SMT heterogeneity, but portability/runtime interactions (OpenMP/threadpool, affinity, nested parallelism, non-hybrid CPUs) are large; M1 keeps it as secondary/future candidate; primary has stronger local, low-risk mechanism evidence.
  - **Scheme A** gives 1.1–3.0x on targeted irregular-N plain-weight shapes, no regression in paired controls, reuses validated copy-B kernel/blocking/scratchpad paths, touches configuration only, and keeps existing behavior as exact fallback.
- Prototype validity: experimental policy guard in isolated worktree passed benchdnn reference correctness on tail/irregular variants (`correctness_policy.txt`, `correctness_variants.txt`: 32x4096:4096x4104/4112/4160, 2x…/8x…/128x…/256x…, 3072, 1000, 1024 all PASS) and achieved the paired speedups in G.3. Formal M2 must add the attribute/tag/M_chunks guards in K/L/M and full test matrix in O/P before merging.

---

## K. Expected files and functions to modify in M2

Minimal formal change (not yet applied):

1. `src/cpu/x64/matmul/brgemm_matmul_utils.cpp`
   - Add a small internal/static helper (e.g., in anonymous namespace near `prefer_single_thread_avx2_f32`, around line 1626–1681) such as `bool use_avx2_f32_plain_large_n_b_copy(const brgemm_matmul_conf_t &bgmmc, const brgemm_matmul_conf_utils_t &bm_conf_utils)` implementing the guard in L/M.
   - Call it in `init_brgemm_matmul_conf` immediately after `VCHECK_BG(compute_blocking_heuristic(...))` (`line 2580–2581`) and before `if (bgmmc.wei_n_blk > bgmmc.N_blk ...)` (`line 2588`): if `!bgmmc.use_buffer_b && helper(...)` then `bgmmc.use_buffer_b = true;`. Placing it after the heuristic lets the helper require the heuristic-selected `M_blk/M_chunk_size` to produce exactly one M chunk (no repeated copies), while still before all downstream consumers (`wei_n_blk` rounding at 2588–2610, tag update 2604, tails 2614–2621, `LDB` 2623, `init_aux_values` 2644, `init_scratchpad` via pd init, JIT descriptor `LDB` at cpp:441–444, copy kernel creation at cpp:593–594).
   - Why not change `use_buffer_b()` in `.hpp`: that decision runs at line 2401 before blocking heuristic, so it cannot check final `M_chunks`; changing it there or adding header API increases scope/ABI surface. No hpp change required; no data structure changes; no public API/ABI change; reuse existing `jit_brgemm_matmul_copy_b_f32_t<Ymm>` and existing scratchpad booking.
2. Optional validation additions (non-core): extend `scripts/project05` shape lists / M1 probe scripts; do not modify upstream tests or lower thresholds. No changes to `src/cpu/x64/brgemm/*`, `brgemm_matmul_copy_utils.cpp`, `brgemm_matmul.cpp`, AVX-512/AMX code, or any other ISA.
3. Documentation/state updates only in `docs/project05` / `PROJECT_STATE.md`.

---

## L. Before/after logic design (M2 formal)

Current logic (v3.14.2, relevant fragment):

```cpp
// hpp:372-407, called at utils.cpp:2401
inline bool use_buffer_b(bool use_heuristic = true) const {
    if (is_runtime_N) return true;
    ... special dtypes / scales / gemv ...
    if (is_amx) return ...;
    const bool is_avx2_f32 = this->is_f32() && bgmmc.isa == avx2;
    size_t big_LDB = is_avx2_f32 ? bgmmc.N >= 128 : bgmmc.N > 256;
    bool is_pow2 = math::is_pow2(bgmmc.N);
    bool is_avx2_simd_tail = is_avx2_f32 && bgmmc.N > 64 && bgmmc.N % 8 != 0
            && !bgmmc.blocked_B;
    bool use_copy_buffer = IMPLICATION(this->is_f32(),
            use_heuristic && (big_LDB && is_pow2));
    return is_avx2_simd_tail || (this->is_f8() && ...) || ...
        || (use_copy_buffer && this->check_is_plain(bgmmc.wei_tag))
        || this->check_is_transposed(bgmmc.wei_tag)
        || bgmmc.wei_tag == acbd || bgmmc.wei_tag == adbc;
}

// utils.cpp:2573-2588
if (prefer_single_thread_avx2_f32(bgmmc, bm_conf_utils)) bgmmc.nthr = 1;
VCHECK_BG(compute_blocking_heuristic(bgmmc, bm_conf_utils, dst_d, attr), ...);
if (bgmmc.wei_n_blk > bgmmc.N_blk && bgmmc.N != bgmmc.N_blk) { ... wei_n_blk rounding / LDB ... }
```

New logic (pseudocode; exact helper in `brgemm_matmul_utils.cpp` after `compute_blocking_heuristic`):

```cpp
// Called after compute_blocking_heuristic(), before wei_n_blk/LDB/tail/buffer setup.
bool should_enable_avx2_f32_plain_large_n_b_copy(
        const brgemm_matmul_conf_t &bgmmc,
        const brgemm_matmul_conf_utils_t &bm_conf_utils) {
    if (bgmmc.use_buffer_b) return false;                  // existing rules unchanged
    if (!bm_conf_utils.is_f32() || bgmmc.isa != avx2) return false;
    if (bgmmc.ndims != 2 || bgmmc.batch != 1) return false;
    if (bgmmc.is_gemv || bgmmc.is_runtime_M || bgmmc.is_runtime_N || bgmmc.is_runtime_K)
        return false;
    if (!bm_conf_utils.check_is_plain(bgmmc.src_tag)
            || !bm_conf_utils.check_is_plain(bgmmc.wei_tag)
            || !bm_conf_utils.check_is_plain(bgmmc.dst_tag)
            || bgmmc.blocked_B || bgmmc.transposed_A || bgmmc.transposed_B)
        return false;
    if (bgmmc.with_bias || bgmmc.with_sum || bgmmc.with_eltwise
            || bgmmc.with_binary || bgmmc.with_src_scales || bgmmc.with_wei_scales
            || bgmmc.with_dst_scales || bgmmc.has_zero_point_a
            || bgmmc.has_zero_point_b || bgmmc.has_zero_point_c
            || bgmmc.s8s8_compensation_required || bgmmc.with_reduce)
        return false;                                     // default-attr contract for M2
    if (bgmmc.M <= 1 || bgmmc.M > 256) return false;      // M1 domain; GEMV/too-large excluded
    if (bgmmc.N < 2304 || bgmmc.K < 2048) return false;   // measured crossover guard
    if (bgmmc.N % 8 != 0 || math::is_pow2(bgmmc.N)) return false; // tail/pow2 already handled
    // single M chunk: copy B at most once per execution (each weight byte used for all M rows)
    const dim_t m_chunks = utils::div_up(bgmmc.M,
            bgmmc.M_blk * static_cast<dim_t>(bgmmc.M_chunk_size));
    if (m_chunks != 1) return false;
    return true;
}

// in init_brgemm_matmul_conf after line 2581:
if (!bgmmc.use_buffer_b
        && should_enable_avx2_f32_plain_large_n_b_copy(bgmmc, bm_conf_utils))
    bgmmc.use_buffer_b = true;
```

- New/old branch: old true stays true; old false with guard true becomes true; all other old false stays false. For guard-enabled shapes: `use_buffer_b=true`, `M_blk=M`/`M_chunk_size=1`, `N_blk=64`, `wei_n_blk=64` (since `N != N_blk`, `rnd_up(64,16)=64`), `LDB=64`, `N_tail = N % 64` (e.g., 8/16/0), `buffer_b_per_thread_sz = 262144` (for K_blk=1024), scratchpad `nthr*262144 = 2 MiB` at 8 threads; copy kernel zero-pads tail block; BRGEMM main/tail kernels unchanged, K order unchanged.
- Fields affected: `use_buffer_b`, `wei_n_blk`, `LDB`, `LDB2`, `copy_B_kernel_` creation, scratchpad `key_brgemm_primitive_buffer_b`, BRGEMM descriptor `LDB`, `buffer_b_*` sizes; `get_data_B_kn_ptr` vs `get_buf_B_ptr` pointer selection. No change to `LDA/LDC/LDD`, blocking parameters, tails formulas, dtype, tag, or public API. No scratchpad increase beyond existing formula; no JIT microkernel rewrite; `brgemm_desc_init` receives `LDB=64` instead of `N` and `brgemm_desc_finalize` already supports this (same path as pow2 copy cases).
- Restore original path: delete helper and its two-line call (or gate false) → byte-for-byte original behavior; alternatively users can force original behavior through existing upstream attributes? No public toggle is added (avoid long-term switch/env burden). Experimental env controls live only in the isolated worktree and are excluded from M2.

---

## M. Applicability domain and fallback path

**Target domain (M2 initial, conservative):**

- x86-64 CPU, effective oneDNN ISA `avx2`, f32 (`src_dt=wei_dt=dst_dt=f32`), `brgemm_matmul_t<avx2>` path, `ndims==2`, `batch==1`, static `M/N/K`.
- `M`: `2 <= M <= 256` (AVX2 heuristic `max_m_blk=256`; includes small-M 2..63 and up to 256; M=1 is GEMV, excluded; M>256 excluded initially because copy may repeat across M chunks).
- `N`: `N >= 2304`, `N % 8 == 0`, non-power-of-two; `N` large enough that direct plain-B stride cost dominates copy cost; pow2 N already covered by existing rule; `N%8!=0` already covered by SIMD-tail rule.
- `K`: `K >= 2048` (including K tails; K=2048 crossover wins ~1.1x; K<=1024 direct/copy parity or copy loss ~3%).
- Single M chunk: `div_up(M, M_blk * M_chunk_size) == 1` (for current heuristic with `M_blk=M`, `M_chunk_size=1`, this yields `M_tail=0`; guard re-checks after heuristic so thread-count-induced M splitting falls back instead of repeating copies).
- Tags: plain `ab` for src/weights/dst (`check_is_plain`), not blocked/prepacked, not transposed; default attributes (no bias/post-ops/sum/scales/ZP/reduce/s8s8 compensation), not runtime, not GEMV; batch=1, 2D.
- Threading: any nthr/affinity; scratchpad scales with `bgmmc.nthr`; policy condition does not depend on thread count (but M2 must verify at 1t/P8/ALL24 and check `M_chunks==1` for each creation nthr).

**Fallback contract (complete upstream preservation):**

- Non-AVX2 ISAs (AVX-512/AMX/AVX2-VNNI-only paths, AArch64, RV64): untouched.
- Non-f32 dtypes (bf16/f16/int8/f8/int4/etc.), f32 non-plain/blocked/prepacked/transposed/batched/runtime, M=1 GEMV, M>256, N<2304, K<2048, N%8!=0 (existing copy rule), pow2 N (existing rule), non-default attrs, arbitrary strides/offsets outside upstream support: old logic and old rejection contract unchanged.
- Any shape not matching the guard uses exactly the original branch (`use_buffer_b` original value) — no broadening of fallback, no silent acceptance of invalid args.
- Recovery: removing the helper/call returns to upstream v3.14.2 behavior; no persistent cache/global state/env vars; no public API change.

**Threshold rationale and cross-hardware risk:**

- `M<=256`: tied to `compute_blocking_heuristic_avx2_f32` max M block (`utils.cpp:1460–1461`), plus `M_chunks==1` ensures copied B is used across all M rows and written once per execution per N/K panel. `M>256` measured copy gains 7–9% at N=4104 but repeats copies; deferred until a reuse/cost model is validated (possible future work; also overlaps upstream #6671 M-chunk cost model conceptually).
- `N>=2304`: measured direct-vs-copy crossover: N=2056 copy loses ~3–5%, N=2304 copy wins ~1.28–1.44x, N=2560 wins ~2.2x, N=3072+ wins 1.6–3.7x; conservative to avoid the N=2056 anomaly. `N%8==0` + non-pow2 selects the gap not covered by existing rules (pow2 and N%8!=0 already copy).
- `K>=2048`: K=512/1024 copy loses ~3–4% at N=4104; K=2048 wins ~1.1x; K=4096 wins ~1.6–2.0x; K=8192 wins ~2.1x.
- Cross-hardware risk: thresholds are empirical on i7-14650HX (Raptor Lake) and use shape only, not product name; on other AVX2 CPUs the crossover may differ. `platform::get_per_core_cache_size(2/3)` was inspected (`diag`: l2=1,048,576 B, l3=1,310,720 B per core/share on this hybrid) and is used in upstream AVX-512 `tune_b_traffic`, but using the existing `per_core_cache_size(3)*nthr` budget made the guard thread-count-dependent and risked enabling small B; M2 should evaluate a cache-aware cost guard or keep these minimum thresholds and validate on additional AVX2 systems/CPUs if available. No machine-name check; no global tuning.

---

## N. Numerical correctness and memory-safety contract

**Input/contract scope (M2 target):**

- 2D f32 MatMul, `batch=1`, static `M,N,K`; `A[M,K]`, `B[K,N]`, `C[M,N]` plain row-major `ab`; contiguous canonical strides (plain tags); no bias/post-ops/scales/ZP/reduce/compensation in initial guard (these fallback to original path). `M,N,K` positive; zero-dim rejected by existing upstream check (`has_zero_dim_memory` pd init); M=1/N=1 GEMV fallback; transposed/prepacked/batched/runtime fallback.
- Stride/leading dimension: plain `ab` strides checked by existing `matmul_helper`/tag matching; copy source stride `copy_B_wei_stride = B row stride bytes = N*4`; `LDB` becomes `wei_n_blk=64`; existing `max_b_stride = K_blk*copy_B_wei_stride <= INT32_MAX` and compressed-address stride checks remain in force; no new integer multiplication added by guard (only comparisons and `div_up(M, M_blk*M_chunk_size)`; values bounded by dimension checks). K/N/M tail values and `get_N_kernel_size`/`get_M_kernel_size` unchanged.
- Numerical semantics: copy only relocates B elements into a compact zero-padded buffer; it does not change K accumulation order or kernel arithmetic (`brgemm_desc_init` gets different `LDB` and same alpha/beta/data types; BRGEMM f32 AVX2 main/tail instruction sequence over K unchanged). Reference comparison uses benchdnn's existing f32 tolerance; no tolerance loosening; no checksum-only validation; repeated executions/thread counts should be deterministic (documented if not); upstream NaN/Inf contract unchanged.
- Bias/post-ops/etc: guard excludes them initially; therefore they execute exactly the original path; M2 must test them (see P) to confirm no accidental interaction and to decide whether to extend the domain only after evidence.

**Memory safety proof points:**

- **No out-of-bounds source reads:** copy kernel iterates `n=0..wei_n_blk` in `simd_w=8` steps; when `current_N_blk - n < simd_w`, AVX2 path uses `load_bytes` exactly `(current_N_blk % 8) * sizeof(f32)` bytes from the source row (`copy_utils.cpp:4692–4703`), and for `n >= current_N_blk` writes only zeros to the destination without reading source (`4771–4775`); rows read are `0..k_iters-1` from the exact `k` block start/tail (`1652–1662`). Source B has shape `[K][N]` with row stride `B_strides[1]`; handler passes `k` rows within K and `n` within N; tail current_N_blk = `N_tail`/`get_N_kernel_size`, so no read past `N-1`/`K-1`. Direct path remains for excluded shapes.
- **No out-of-bounds destination writes:** destination `get_buf_B_ptr(ithr, k_blk_idx, n_blk_idx, gb)` points inside `[ithr*buffer_b_per_thread_sz, (ithr+1)*...)`; `buffer_b_per_thread_sz = tr_b_dt_sz * rnd_up(N_blk,LDB) * rnd_up(K_blk,wei_k_blk) * brgemm_batch_size * K_chunk_size`; copy writes `k_iters * wei_n_blk * 4` bytes per call with `k_iters <= K_blk`/K_tail and `wei_n_blk == LDB == 64`, within the booked `nthr * buffer_b_per_thread_sz` scratchpad (`utils.cpp:3098–3100`); no cross-thread overlap (`ithr` indexing). Buffer is granted by oneDNN scratchpad per execution (`brgemm_matmul.cpp:1719–1742`) and initialized/padded by copy; no persistent cache/global state.
- **No uninitialized padding read:** AVX2 f32 copy writes zero for columns `[current_N_blk, wei_n_blk)`; BRGEMM tail kernel uses `vN=N_tail` (or main `N_blk`) so only valid columns contribute; K tail uses exact `K_tail` with copy `k_iters=K_tail`; no uninitialized buffer read in tested tails (4104/4112/4160 etc.).
- **No source modification:** copy reads B read-only; A/C untouched except kernel output; original weights matrix remains intact (test can verify B unchanged if desired; not required for functional correctness).
- **Scratchpad capacity/overflow:** no change to booking formula; `use_buffer_b` adds existing booking at `3098`; `max_b_stride` check uses `K_blk * copy_B_wei_stride` (same as original for `copy_B_wei_stride` row stride), prevents over-INT32 JIT compressed addressing; buffer sizes fit `dim_t` (existing checks; for target N<=2^31/4? existing stride checks reject huge strides); policy guard adds no multiplication with `N*K`.
- **Thread safety:** per-thread scratchpad; no shared writes; source B read-only; concurrent executions have separate scratchpads (oneDNN contract); no static/global data in final implementation.
- **Fallback safety:** guard false → exact pre-M1 `use_buffer_b` result and all downstream computations unchanged; invalid upstream parameters still rejected by existing checks (no relaxation).

**M1 prototype validation evidence (isolated build):**

- `correctness_policy.txt` / `correctness_variants.txt`: benchdnn `--mode=C --dt=f32 --stag=ab --wtag=ab --dtag=ab --impl=brg_matmul:avx2` passed on `32x4096:4096x4104`, `4112`, `4160`, `2x4096:4096x4104`, `128x4096:4096x4104`, `256x4096:4096x4104`, `32x4096:4096x3072`, `1000`, `1024`, plus forced-copy-on `8x…`, `127x129:129x63`, `128x128`, `1000x1000`, `1023x1025:1025x769`, and M_chunk=2 `512x512` (reference tolerance, default benchdnn checks; no upstream test changes). Formal M2 must add Debug build, all gtests, full boundary/tail/attr/fallback matrix and bitwise repeatability checks (see O/P).

---

## O. M2 implementation task list (after review/authorization; not yet done)

1. Re-check upstream `main`/PR #6671 family for AVX2 overlap; keep fixed base v3.14.2 branch and scope.
2. Apply minimal change in `src/cpu/x64/matmul/brgemm_matmul_utils.cpp` only: helper + post-heuristic call with the exact guards in L/M (including plain tags, default attrs, `M_chunks==1`). No `.hpp` change unless a helper declaration is needed (keep static in `.cpp`); no JIT/kernel changes; no env vars.
3. Build Release + Debug (same CMake options as M0); run:
   - `api-c` Release/Debug, `ctest -C Release -R "^(api-c|test_matmul)$"`, `test_matmul.exe` Release/Debug, `test_gemm_f32.exe` Release;
   - benchdnn correctness `inputs/matmul/test_matmul_smoke`, `shapes_2d`, targeted M/N/K matrix (including boundary/tail/attrs/fallback in P), irregular/large shapes, transposed/blocked/batch/runtime-dim rejection contracts;
   - determinism/reference checks: repeated same-config executions across thread counts; no tolerance loosening; no checksum-only.
4. Validate policy prototype behavior with diagnostic build if needed (after formal change, verify `use_buffer_b`, `LDB=64`, `M_chunks=1`, copy calls/bytes, scratchpad 2 MiB at nthr=8, no copy on excluded shapes); do not ship diagnostics/env controls.
5. Performance acceptance (same machine/compiler/ISA/descriptors/affinity; predefined target + independent validation sets; interleaved paired baseline/candidate processes, full raw samples, median/range; 1t/P8/ALL24; target shapes 2..256 x 4096 x {2304,3072,4104,4112,4160,6144}, K=2048/8192 variants; controls M0 baseline shapes; check no regression beyond noise, especially excluded N=2056/1000/768/1536, small shapes, pow2 paths, M>256; report honest failures).
6. Re-run upstream overlap check, update `PROJECT_STATE.md`/`PERFORMANCE.md`/evidence, keep raw logs in `docs/project05/evidence/` (new stage subfolder), clean experimental artifacts from formal branch; review/commit only with authorization.

---

## P. Test and performance acceptance matrix (M2 gate)

**F1 target loads (predefined):**
- Plain `ab` f32, P8/1t/ALL24: `32x4096:4096x4104/4112/4160/3072/6144/2304`, `8x4096:4096x4104`, `2x4096:4096x4104`, `64x4096:4096x4104`, `128x4096:4096x4104`, `256x4096:4096x4104`, `32x2048:2048x4104`, `32x4096:4096x2056` (fallback), irregular K `32x2056:2056x4104`, rectangular `M<N`, `M>N`.
- Independent validation loads (not used for tuning): e.g., `16x4096:4096x4101` (existing tail copy), `32x2048:2048x3072`, `128x2048:2048x4160`, `7x4096:4096x4104`, `33x4096:4096x3072`, `16x4096:4096x8200`.

**F2 boundary/fallback loads:**
- M/N/K = 1 (GEMV fallback), M=2,3,7,8,15,16,31,32,63,64,127,128,255,256,257 (M>256 fallback), M block boundary before/after; N=64,65,127,128,129,1000,1024,2047,2048,2056,2303,2304,2305,3072,4096,4104,4112,4160,8192; K=1,16,63,64,1024,2047,2048,2049,4095,4096,8192; SIMD width boundaries N%8 = 0/7/1, k boundary; tails N_tail 8/16/32/63; M tail; rectangular; zero dims (upstream reject/contract); large matrix; transposed `ba`, prepacked `any`/blocked, batched 3D/4D, bias, post-ops (eltwise/sum/binary), runtime dims; single and multi-thread (1t/P4/P8/ALL24/E8), and unsupported combinations verify rejection contract (no new support expected).
- Verify excluded paths select exact old config (`use_buffer_b` unchanged) and results.

**F3 numerical correctness:**
- Reference MatMul/benchdnn existing tolerance per f32; no tolerance change; no checksum-only; test random inputs, zeros, mixed sign, representable large/small values, accumulation error, tails, output completeness; NaN/Inf per upstream existing contracts; bitwise determinism for repeated same-config executions/thread counts (not requiring different legal FP orders to be bit-identical); verify source B unmodified; Debug build checks; gtests (`test_matmul`, `test_gemm_f32`), `api-c`, benchdnn smoke/shapes; run all existing tests unmodified.

**F4 performance acceptance:**
- Same machine, compiler, ISA, thread config, memory descriptors, weight reuse condition, input shapes, cold/warm definition; at least 3 independent processes (prefer interleaved paired ≥5 for noisy host); adequate warm-up; raw full samples; median and range; non-target regression matrix (M0 21+ shapes at 1t/P8/ALL24, batch, GEMV, prepacked/transposed); target speedups must hold against paired baseline; predefine primary target and independent validation loads; report failures/regressions honestly; no cherry-picking after measurement. Acceptance: target shapes show measured improvement (expected ≥1.1x, typical 1.3–3x; no regression on controls beyond noise) with all correctness gates pass; AVX-512/AMX/non-f32/other primitives unchanged.

---

## Q. Known risks, limitations, blockers

- **Environment:** Windows-only MSVC/MSVC vcomp OpenMP 2.0; no WSL distro/GCC/Clang/perf/objdump/readelf; non-admin → no hardware PMU/ETW; no cycles/IPC/cache-miss/DRAM counters. All bottleneck evidence is wall-clock, affinity/topology, CPUID, JIT dumps, source and software copy counters; this is explicitly not hardware traffic.
- **Measurement noise/variance:** laptop turbo/thermal/OS background causes run-to-run differences; direct plain-B path is highly sensitive to allocation/layout (e.g., `32x4096:4096x4104` baseline P8 range 2.38–5.12 ms across 5 pairs; sequential runs showed ~3–6% global drift, and one sequential policy summary is misleading; final M1 conclusion uses interleaved paired A/B). Benchdnn Windows timer `ticks_now()==0`; no RDPMC.
- **Threshold empirical:** N>=2304, K>=2048, M<=256 guards are validated on i7-14650HX/Raptor Lake only; cross-hardware crossover may differ. Existing `platform::get_per_core_cache_size(3)` on hybrid returns a thread-share-like 1.25 MB value, making naive cache-budget thresholds thread-count-dependent; M2 can refine with a robust cost model or keep conservative thresholds; no product-name hardcode.
- **Prototype gaps before M2:** worktree prototype checked shapes/tails correctness but did not yet apply attr/plain-tag/2D/batch guards or post-heuristic `M_chunks==1` check; it also did not test bias/post-ops/batched/transposed under new policy (they were not validated); M2 must implement exact guards and full matrix. Under ALL24, heuristic may choose smaller M_blk for some M<=256/N (e.g., possible M_chunks>1), so the post-heuristic `M_chunks==1` guard is required to avoid repeated copy regressions.
- **Untested hardware/runtimes:** non-hybrid AVX2, AMD AVX2, TBB/threadpool runtimes, Linux/Clang/sanitizers, huge N/K stride edge cases; upstream supports other layouts/BF16/INT8 etc. untouched; performance on AVX-512/AMX not affected (upstream #6671 covers AVX-512 separately).
- **Upstream evolution:** main active (#6671/#6717/#6718 merged, IR GEMV PRs); re-check before M2 and during implementation; do not duplicate/repackage upstream changes; keep v3.14.2 baseline comparisons.
- **Repository:** `origin` added but empty/unpushed; no commit/push performed (per authorization; awaiting review); experiment worktree `D:\_w05_m1_exp` kept outside workspace for reproducibility; formal branch working tree only has untracked project docs/scripts/tools additions.
- **Evidence hygiene:** some early sequential/forced summaries are superseded noisy diagnostics (notably `summary_policy_final.txt` / sequential `summary_policy_valset.txt` drift); use `summary_m1_ab.txt` for final paired numbers; evidence index in `evidence/m1/README.md` clarifies.

---

## R. Final conclusion

M1 established the real AVX2 FP32 BRGEMM MatMul call chain, separated primitive-creation/JIT/execution responsibilities, documented the true role and contracts of `use_buffer_b` (performance compaction/zero-padding for plain/tail f32 vs mandatory layout/conversion for transposed/runtimeN/special paths), quantified B-buffer data movement with software instrumentation and theoretical formulas (no fabricated PMU data), and separated packing, blocking, buffer, thread-count, layout and cache-state factors with controlled experiments.

The decisive mechanism is the plain-B traversal/copy policy: direct plain `ab` f32 B access on AVX2 has severe large-stride/irregular-N cost (copy vs direct 1.3–3.5x at large N; baseline misses non-pow2 large-N cases), while copy adds bounded one-pass scratchpad fill for `M<=256/M_chunks=1` and larger N/K is clearly past the crossover. Blocking sensitivity and M_chunk reuse show existing blocking is near-optimal and copying-reuse tuning is not a reliable win; thread-count adaptation remains a valid secondary direction but is not selected for M1 implementation. A narrow, configuration-only policy extending copy-B to AVX2 f32 plain static 2D batch-1 `1<M<=256`, `M_chunks==1`, `N>=2304`, `K>=2048`, `N%8==0`, non-pow2 shapes (with default attrs and full fallback) is supported by interleaved paired evidence: target speedups 1.11–2.97x (typical 1.3–2.0x), controls/excluded shapes unchanged within noise, tail/irregular reference correctness passed on the prototype, and upstream main does not have this AVX2 extension (only AVX-512 #6671 in different M/ISA domain).

**M1 gate: PASS — READY FOR M2 IMPLEMENTATION.** Formal M2 code is not implemented on `project05/main`; next action is review/authorization and then the minimal `brgemm_matmul_utils.cpp` change + full acceptance matrix in O/P.
