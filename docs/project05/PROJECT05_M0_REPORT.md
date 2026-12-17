# PROJECT 05 (老五) — M0 REPORT
## Repository Takeover, Baseline & Optimization Discovery

Date: 2026-12-17
Fixed source: oneDNN `v3.14.2` / `4db284662a37cf46401655b5ee99391d9de52c00`
Stage result: **PASS — READY FOR M1** (local evidence complete; see Q)

---

## A. Repository and upstream version

- Workspace: `D:\oneDNN-CPU-Performance-Engineering` (pre-existing directory contained only `.idea/`; no Git and no oneDNN checkout). The pre-existing `.idea/` was preserved untouched; no other project directory was accessed.
- Upstream: `https://github.com/uxlfoundation/oneDNN.git`.
- Selected fixed version: **tag `v3.14.2`**, commit **`4db284662a37cf46401655b5ee99391d9de52c00`** (commit date 2026-10-06; release published 2026-11-04). It is the latest non-prerelease GitHub release as of 2026-12-17 (`v3.15-rc` is a prerelease).
- Local setup: `git init`, `upstream` remote added, `git fetch --no-tags upstream refs/tags/v3.14.2:refs/tags/v3.14.2`, then branch `project05/main` checked out at the tag. Full upstream history retained (23937 commits reachable at tag). `LICENSE`, copyright headers, `THIRD-PARTY-PROGRAMS`, and all third-party sources are intact and unmodified.
- Remotes: `upstream` only. No personal fork/`origin` was created: `gh` is absent, no GitHub credentials exist in git credential storage, and GitHub API lookup for account `wangwang654321` returns 404. This is not fabricated; all work is local against the pinned upstream tag.
- Workspace status: `git diff --stat` is empty (no tracked oneDNN file modified). Untracked additions: `AGENTS.md`, `PROJECT_STATE.md`, `docs/project05/`, `scripts/project05/`, `tools/project05/` (plus pre-existing `.idea/`). Build directories are ignored by upstream `.gitignore`.
- Version-string detail: at tag `v3.14.2`, upstream `CMakeLists.txt` still sets `PROJECT_VERSION "3.14.1"`; `ONEDNN_VERBOSE` reports `oneDNN v3.14.1 (commit 4db28466...)`. This is an upstream tag detail.
- Selection rationale: latest stable release, x86-64 AVX2/FMA and AVX-512/AMX backends, Xbyak JIT, benchdnn, MSVC/Windows support, fixed SHA for reproducibility. Build requirements from actual source/docs: CMake >= 3.13, default C++11 for the library, OpenMP runtime, CPU-only (`ONEDNN_GPU_RUNTIME=NONE`), shared library. Known risks: upstream is active (main ahead; see I), Windows OpenMP is MSVC vcomp 2.0, and the CMake version string is stale relative to the tag.

## B. Hardware and operating system

Independent probe: `tools/project05/cpu_probe/cpu_probe.cpp` → `docs/project05/evidence/cpu_probe.txt`.

- Laptop: Lenovo Legion Y7000P IRX9 (model 83DG), BIOS NMCN27WW. OS: Windows 11 Home 10.0.26300.
- CPU: Intel Core i7-14650HX, family 6 model 183 (0xB7) stepping 1. Physical cores: 16. Logical processors: 24. One processor group, one NUMA node, process affinity mask `0xFFFFFF`.
- Hybrid topology (Windows `GetLogicalProcessorInformationEx`): cores 0–7 are P-cores (`efficiencyClass=1`, SMT enabled) covering logical CPUs 0–15 as pairs {0,1}…{14,15}; cores 8–15 are E-cores (`efficiencyClass=0`, no SMT) covering logical CPUs 16–23.
- Caches: line 64 B. P-core: L1d 48 KB 12-way, L1i 32 KB 8-way, private L2 2 MB 16-way. E-core: L1d 32 KB 8-way, L1i 64 KB 8-way; L2 4 MB 16-way shared per 4 E-cores (two clusters: CPUs 16–19 and 20–23). Shared L3: 30 MB 12-way.
- Actual ISA (CPUID + XGETBV): SSE3/SSSE3/SSE4.1/SSE4.2, AVX, FMA, F16C, BMI1/BMI2, AVX2, **AVX-VNNI** supported. AVX-512F/DQ/IFMA/PF/ER/CD/BW/VL/VBMI/VNNI and AMX all **not supported**; XCR0 supported/current = `0x7` (x87+SSE+AVX only). oneDNN effective ISA string: `Intel AVX2 with Intel DL Boost` (`avx2_vnni`).
- Memory: 16 GB DDR5-5600 single module (15.71 GiB visible, 6.6 GiB free at probe time). GPU (NVIDIA RTX 4060 Laptop) is out of scope.

## C. Toolchain and performance observation capability

| Item | Status |
|---|---|
| WSL2 | Kernel 2.6.3 installed, but **no Linux distribution registered** (`wsl -l -v` empty) → no Linux build path used |
| Compiler | MSVC 19.44.35228 (VS 2022 Community 17.14.37 at `D:\新言的vs2022`); Windows SDK 10.0.26100.0; no GCC/Clang/clang-cl |
| Build tools | CMake 4.4.2, Ninja 1.13.2, MSBuild 17.14; Git 2.55.0.windows.2 |
| Other tools | `dumpbin.exe` present in MSVC bin; `objdump`, `readelf`, `gdb`, `perf`, `llvm-objdump` missing; Python absent (WindowsApps stub exits 9009); `gh` absent |
| oneDNN build | Release + Debug CPU-only shared library, benchdnn, targeted gtests, `api-c` all built |
| CPUID/topology/affinity | Available via independent probe and process affinity masks; `OMP_NUM_THREADS` honored by MSVC OpenMP (vcomp 2.0; reports `runtime:OpenMP,nthr:N`) |
| Hardware PMU | **Unavailable**: needs `perf` (no WSL distro) or Windows ETW/xperf kernel providers; current shell is non-admin, so no xperf trace was attempted. `benchdnn` Windows timer uses `high_resolution_clock`; `ticks_now()` returns 0, so cycles/frequency columns are not usable. `BENCHDNN_USE_RDPMC` is OFF by default. |
| JIT inspection | `ONEDNN_JIT_DUMP=1` works; dumps binary kernels (`dnnl_dump_cpu_*`) usable with an external disassembler (not available locally). File names/sizes used as evidence. |
| Sanitizers | Not run in M0: oneDNN `ONEDNN_USE_CLANG_SANITIZER` is Linux/Clang-only; Clang absent. Debug build used for functional checks. |

No PMU/cycle/IPC/cache-miss number was fabricated; all bottleneck evidence below is wall-clock timing, affinity/topology, JIT dumps, and source analysis.

## D. Build and test results

Release configure/build (logs: `evidence/configure_release.log`, `configure_release_final.log`, `build_release.log`):

```powershell
cmake -S . -B build\win-release -G "Visual Studio 17 2022" -A x64 `
  -DCMAKE_BUILD_TYPE=Release -DONEDNN_BUILD_TESTS=ON -DONEDNN_BUILD_EXAMPLES=OFF `
  -DONEDNN_GPU_RUNTIME=NONE -DONEDNN_CPU_RUNTIME=OMP -DONEDNN_LIBRARY_TYPE=SHARED
cmake --build build\win-release --config Release --target benchdnn test_matmul test_gemm_f32 api-c --parallel 16
```

Debug configure used `build\win-debug` and `-DCMAKE_BUILD_TYPE=Debug`, building `benchdnn test_matmul api-c` (`evidence/configure_debug.log`, `build_debug.log`). Both builds completed with no compile/link errors. `dnnl.dll` (~26 MB Release) was copied next to test executables so they run from their output directories.

| Test | Result |
|---|---|
| `api-c` Release / Debug | exit 0 / exit 0 |
| `ctest -C Release -R "^(api-c|test_matmul)$"` | 2/2 passed (`evidence/ctest_basic_release.log`) |
| `test_matmul.exe --gtest_brief=1` Release | 64 ran: 47 passed, 17 skipped (engine lacks some dtypes), 0 failed (`gtest_test_matmul_release.log`) |
| `test_matmul.exe --gtest_brief=1` Debug | 64 ran: 47 passed, 17 skipped, 0 failed (`gtest_test_matmul_debug.log`) |
| `test_gemm_f32.exe --gtest_brief=1` Release | 119 ran: 117 passed, 2 skipped (non-zero offsets unsupported), 0 failed (`gtest_test_gemm_f32_release.log`) |
| benchdnn `--mode=C --dt=f32 --batch=inputs/matmul/test_matmul_smoke` | 250 tests: 131 passed, 113 skipped, 6 mistrusted, 0 unimplemented/failed (`benchdnn_smoke.log`); impls: `ref_int8:any` 96, `brg_matmul:avx2` 23, `ref:any` 18 |
| benchdnn `--mode=C --dt=f32 --stag=ab --wtag=ab --dtag=ab --batch=inputs/matmul/shapes_2d` | 10/10 passed, 100% `brg_matmul:avx2` (`benchdnn_shapes_2d_ab.log`) |
| benchdnn manual correctness (irregular/GEMV, ab/ba) | 4/4 passed (`brg_matmul:avx2`) |
| benchdnn `--mode=B` bitwise determinism sample (7x13, 128x128, 1023x1025x769) | 3/3 passed (`benchdnn_bitwise_sample.log`) |
| Debug benchdnn sample (7x13, 128x128, 33x65x17) | 3/3 passed (`benchdnn_debug_sample.log`) |

## E. oneDNN CPU architecture survey (as verified in this checkout)

- Public entry: `include/oneapi/dnnl/dnnl.h:3774` `dnnl_matmul_primitive_desc_create` → `src/common/matmul.cpp:799` calls `matmul_desc_init` (`src/common/matmul.cpp:645`) then `primitive_desc_create`.
- Engine dispatch: `src/common/primitive_desc_iterator.hpp:45` obtains `engine_->get_implementation_list(op_desc)`; CPU engine declares `get_matmul_impl_list` (`src/cpu/cpu_engine.hpp:64–76`), defined in `src/cpu/matmul/cpu_matmul_list.cpp:120`. The list order for our ISA: `brgemm_matmul_t<avx2_vnni_2>`, `<avx2_vnni>`, `<avx2>`, then `gemm_f32_matmul_t`, `ref_matmul_t`, etc.
- Concrete primitive: `src/cpu/x64/matmul/brgemm_matmul.hpp:54` `brgemm_matmul_t<isa>::pd_t` (`DECLARE_COMMON_PD_T(JIT_IMPL_NAME_HELPER("brg_matmul:", isa, ""), ...)`), `brgemm_matmul.cpp:138` `pd_t::init` validates ISA/dtypes and calls `init_brgemm_matmul_conf` (`brgemm_matmul.cpp:341`, `brgemm_matmul_utils.cpp:1907`).
- ISA/dtype gating: `check_isa_with_datatype` (`brgemm_matmul_utils.cpp:247`) allows f32 only for `avx512_core` or `avx2` (plus special BF32 path). Therefore on this `avx2_vnni` machine, `<avx2_vnni_2>`/`<avx2_vnni>` reject plain f32 and `<avx2>` is selected: confirmed by verbose output `matmul,brg_matmul:avx2` (`evidence/benchdnn_verbose_128.log`). VNNI is not used for f32 compute.
- Configuration/blocking: `init_brgemm_matmul_conf` sets `bgmmc.nthr = dnnl_get_max_threads()` (line 1917), resolves GEMV applicability/strategy (lines 2294/2326), sets `use_buffer_b = bm_conf_utils.use_buffer_b()` (line 2401; definition `brgemm_matmul_utils.hpp:372`), optionally overrides to 1 thread via `prefer_single_thread_avx2_f32` (line 2573; definition line 1640), then calls `compute_blocking_heuristic` (line 2580), which dispatches f32 AVX2 to `compute_blocking_heuristic_avx2_f32` (line 1446) and AVX-512 to `compute_blocking_heuristic_avx512` (line 1195). Blocking selects `M_blk/N_blk/K_blk`, chunk counts, `nthr_k`, and buffer usage; after it, B-tag/LDB/C-buffer parameters and scratchpad sizes are finalized.
- Kernel creation: `brgemm_matmul_t<isa>::init` (`brgemm_matmul.cpp:546`) creates JIT descriptors via `brgemm_desc_init` (line 441) and kernels via `brgemm_kernel_create` (line 568), plus copy-B/copy-A/reducer/accumulator kernels (`create_brgemm_matmul_copy_b` in `brgemm_matmul_copy_utils.cpp:7104`, `jit_brgemm_matmul_copy_b_f32_t` at line 4606). `brgemm_kernel_create` (`src/cpu/x64/brgemm/brgemm.cpp:704`) tries IR kernels first (GEMV → `create_brgemv_ir_kernel`, line 720; GEMM → IR BRGEMM) and falls back to Xbyak `create_brgemm_kernel` (line 728).
- JIT code: AVX2 f32 BRGEMM microkernel in `src/cpu/x64/brgemm/jit_brgemm_kernel.cpp` (`generate()` line 4269; FMA usage at lines 3298, 3484, 3515, 3768); GEMV blocking in `src/cpu/x64/brgemm/brgemm_utils.cpp:820` (`brgemm_blocking_vmm_gemv`); IR GEMV in `src/cpu/x64/brgemm/brgemv_ir.cpp` (support check line 636, rejects `brg.transA` at line 652 in v3.14.2).
- Execution: `brgemm_matmul_t::execute` (`brgemm_matmul.hpp:77`) → `execute_body` (`brgemm_matmul.cpp:662`); `brg_matmul_exec_ctx_t` ctor (line 1689) binds user pointers/scratchpad buffers; `nthr_ = min(dnnl_get_current_num_threads(), bgmmc.nthr)` (line 2011) and `num_threads_used_` determine team size; `parallel(num_threads, ...)` (`src/common/dnnl_thread.hpp:268`) partitions batch/M/N chunks with `balance211`, optionally K-reduction for huge K; inner loop copies A/B chunks (`copy_a_chunk_in_buffer`, `copy_b_chunk_in_buffer`) and invokes `compute_kernel` → JIT BRGEMM kernel. Post-ops/bias/scales/reductions handled in JIT and buffer paths.
- ISA detection: `src/cpu/x64/cpu_isa_traits.hpp:129–133` enum (`avx2`, `avx2_vnni`, `avx2_vnni_2`, …); `cpu_isa_traits.cpp` (`get_isa_info_t` ~line 192, `get_effective_cpu_isa` line 252) via Xbyak CPUID. `DNNL_MAX_CPU_ISA`/`ONEDNN_MAX_CPU_ISA` and `DNNL_CPU_ISA_HINTS` supported.
- Hybrid topology support already present: `src/cpu/x64/platform.cpp` (`find_representative_cpu` line 72, `hybrid_core_cache_sizes_t` line 226, `is_hybrid()` line 444, `get_per_core_cache_size()` line 471) uses Xbyak `CpuTopology` to report conservative per-core cache sizes on hybrid CPUs. It is used by cache/blocking heuristics, not thread placement.
- Threading runtime: OpenMP (`DNNL_CPU_THREADING_RUNTIME=OMP`), MSVC vcomp 2.0; `OMP_NUM_THREADS` sets `dnnl_get_max_threads()`. TBB and THREADPOOL runtimes were not built/used.
- benchdnn: official driver `tests/benchdnn/matmul/matmul.cpp`; modes C/P/B/F etc.; perf templates support create time (`%ctime%`) and min/avg/max execution time; affinity is external via process mask. Default tags in `test_matmul_all` include `any`.

## F. MatMul/GEMM actual execution path (verified)

```text
dnnl_matmul_primitive_desc_create (include/oneapi/dnnl/dnnl.h:3774)
  → dnnl_matmul_primitive_desc_create / matmul_desc_init (src/common/matmul.cpp:799 / 645)
  → primitive_desc_iterator_t using engine implementation list (src/common/primitive_desc_iterator.hpp:45)
  → cpu_engine::get_matmul_impl_list (src/cpu/matmul/cpu_matmul_list.cpp:120)
  → brgemm_matmul_t<avx2>::pd_t::init (src/cpu/x64/matmul/brgemm_matmul.cpp:138)
      → check_isa_with_datatype (brgemm_matmul_utils.cpp:247): f32 requires avx2/avx512_core
      → init_brgemm_matmul_conf (brgemm_matmul_utils.cpp:1907)
          → is_gemv_applicable / get_gemv_strategy (2294/2326)
          → use_buffer_b (brgemm_matmul_utils.hpp:372, called at 2401)
          → prefer_single_thread_avx2_f32 (utils.cpp:1640, called at 2573)
          → compute_blocking_heuristic → compute_blocking_heuristic_avx2_f32 (utils.cpp:1821/1446)
      → brgemm_desc_init + brgemm_kernel_create (brgemm_matmul.cpp:441/568 → brgemm.cpp:704)
          → IR kernel (brgemv_ir / brgemm IR) else Xbyak jit_brgemm_kernel_t (AVX2 FMA)
  → execution: dnnl_primitive_execute → brgemm_matmul_t::execute (hpp:77) → execute_body (cpp:662)
      → brg_matmul_exec_ctx_t (cpp:1689), nthr_ = min(current threads, bgmmc.nthr) (cpp:2011)
      → parallel(num_threads, ...) (src/common/dnnl_thread.hpp:268)
      → copy_b_chunk_in_buffer/copy_a_chunk_in_buffer if use_buffer_b/use_buffer_a
      → brgemm JIT kernel call per (M,N,K) block (compute_kernel) + post-ops
```

Observed evidence: `evidence/benchdnn_verbose_128.log` prints `info,cpu,runtime:OpenMP,nthr:24`, `info,cpu,isa:Intel AVX2 with Intel DL Boost`, and `primitive,exec,cpu,matmul,brg_matmul:avx2,undef,src:f32::blocked:ab wei:f32::blocked:ab dst:f32::blocked:ab,,,128x128:128x128,...`. Execution statistics over the session show `brg_matmul:avx2` for all f32 benchmark shapes; no `gemm:jit:f32` or reference fallback was selected.

Memory/layout facts: for plain `ab` weights, `use_buffer_b` decides whether B is packed per execute into a thread-local scratchpad buffer (`jit_brgemm_matmul_copy_b_f32_t`); for `wtag=any` the primitive descriptor selects a blocked B layout and benchdnn reorders weights once before timing. GEMV (M=1 or N=1) uses `gemm_strategy_t` (`m1_B_plain`, `m1_B_trans`, `n1_A_plain`, `n1_A_trans`); `m1_B_plain`/`n1_A_trans` use the legacy transposed-A Xbyak GEMV kernel, while non-transA uses the new IR GEMV kernel (confirmed by `evidence/jit_dump_1x4096_ab` = `jit_brgemm_kernel_t` vs `jit_dump_1x4096_ba` = `jit_brgemv_ir_kernel_t`).

## G. Baseline performance results

Full data: `docs/project05/PERFORMANCE.md`, `evidence/perf_baseline.csv`, `evidence/perf_baseline_summary.md`. Key values (f32, ab/ab/ab, median of 3 independent processes' min time):

| shape | 1t ms | P8 ms | E8 ms | P16 ms | ALL24 ms | P8 GFLOPS |
|---|---:|---:|---:|---:|---:|---:|
| 7x13:13x9 | 0.0008 | 0.0007 | 0.0017 | 0.0007 | 0.0007 | 2.3 |
| 64x64:64x64 | 0.0041 | 0.0024 | 0.0053 | 0.0030 | 0.0035 | 218.5 |
| 128x128:128x128 | 0.0284 | 0.0072 | 0.0163 | 0.0092 | 0.0121 | 582.5 |
| 257x513:513x257 | 0.4623 | 0.0874 | 0.2466 | 0.0997 | 0.1136 | 775.4 |
| 512x512:512x512 | 1.7922 | 0.2717 | 0.7250 | 0.3010 | 0.3049 | 988.0 |
| 1024x1024:1024x1024 | 15.1884 | 2.3187 | 5.8633 | 2.3905 | 2.4122 | 926.2 |
| 2048x2048:2048x2048 | 127.1320 | 20.9125 | 54.1142 | 21.2942 | 21.4653 | 821.5 |
| 4096x4096:4096x4096 | 1048.0800 | 170.7990 | 448.9340 | 173.1580 | 182.2810 | 804.7 |
| 1x4096:4096x4096 | 4.2224 | 1.4223 | 1.7076 | 1.3038 | 1.5431 | 23.6 |
| 32x4096:4096x4096 | 12.8841 | 2.1580 | 4.4042 | 2.1218 | 2.2771 | 497.6 |

- Single-thread throughput peaks at ~148–150 GFLOPS (near AVX2 FMA peak on this CPU); 8 pinned P-cores reach a median of ~805–988 GFLOPS (best 512x512 process sample 1144.7 GFLOPS). The existing AVX2 BRGEMM kernel is efficient for regular large shapes.
- E8 ≈ 1/3 of P8 throughput (1024²: 366 vs 926 GFLOPS). P16 ≈ P8 on large shapes (SMT not useful for compute-bound GEMM). ALL24 is slower than pinned P8 by 6–40% on most shapes (128x128 0.0121 vs 0.0072 ms; 4096² 182.3 vs 170.8 ms).
- 3D batched P8: 4x64x64 0.0034 ms, 8x128x128 0.0379 ms, 32x16x64:32x64x128 0.0171 ms (P8 best on all three; ALL24 5–41% slower). Details in PERFORMANCE.md.
- Primitive creation: cold ~0.47–1.01 ms, cache hit ~0.007–0.016 ms; ~1 µs execution floor for tiny shapes.

## H. Profiling and bottleneck evidence

Profiling limitation: no hardware PMU/ETW; therefore no IPC/cache-miss/cycles. Evidence is from controlled timing sweeps, CPUID/topology, JIT dumps, and source.

1. **Hybrid P/E execution imbalance under OpenMP (largest default-thread bottleneck).**
   - Pinned P8 vs ALL24: 128x128 0.0072 vs 0.0121 ms (40% faster); 128x128x64 0.0040 vs 0.0081 ms (2.0x); 127x129x63 0.0046 vs 0.0091 ms (1.98x); 512x512 0.2717 vs 0.3049 ms; 4096x4096 170.8 vs 182.3 ms (6%). E8 is ~3x slower per unit work. Unpinned sweeps show OS placement across P/E cores is unstable; P/E attribution requires process affinity masks.
   - Source: `bgmmc.nthr = dnnl_get_max_threads()` (24) and equal `balance211` work partition; no core-efficiency weighting or affinity. `platform.cpp` has hybrid topology only for cache-size queries. Upstream issue #1844 explicitly leaves core type selection to OS/runtime.
2. **Plain f32 weights with small M / non-pow2 N suffer B-traffic/layout penalties (AVX2).**
   - At P8: 32x4096:4096x4104 ab=3.98 ms vs wany=1.70 ms (2.34x); N=4096 ab=2.15 vs wany=1.62 (1.33x); M=8,N=4096 ab=1.64 vs wany=0.98 (1.68x); M=2 ab=1.50 vs 0.91 (1.64x). Full sweep in PERFORMANCE.md §6.
   - Source: `use_buffer_b()` (brgemm_matmul_utils.hpp:372) enables plain-f32 B copy only when `N>=128 && is_pow2(N)` (or N%8!=0 tail). For non-pow2 16-aligned N (e.g., 4104/4112/4160), B is read directly with LDB=N and small M; `compute_blocking_heuristic_avx2_f32` (utils.cpp:1446) only tunes m_blk/n_chunk_size and has no B-traffic term. Confirmed on upstream main that this AVX2 logic is unchanged; PR #6671 only adds `tune_b_traffic` for `avx512_core` with M 64..1024 (and backports #6717/#6718).
3. **Binary thread-count choice for small/medium AVX2 f32 shapes.**
   - `prefer_single_thread_avx2_f32` (utils.cpp:1640) returns only 1 or unchanged (24); its comment explicitly notes no step-by-step reduction unlike gemm:jit. Unpinned sweep (`evidence/perf_small_unpinned.csv`): 64x256 5.2 µs at 4t vs 7.3 at 24t; 127x129x63 4.4 at 8t vs 9.0 at 24t; 128x128x64 4.0 at 8t vs 8.1 at 24t; 128x128 9.6 at 4t/8t vs 11.9 at 24t. For 257x513, 24t (112.6 µs) is best unpinned vs 8t (146.6 µs), so selection must be work-aware.
   - Source: `init_brgemm_matmul_conf` line 2573; exec team size derived at brgemm_matmul.cpp:2011–2021 and getter line 2688.
4. **GEMV M=1 plain-B uses legacy Xbyak transA GEMV kernel; 1t gap 1.3–2.7x vs transposed-B IR GEMV.**
   - Evidence: 1x4096:4096x4096 1t 4.12 vs 1.58 ms; 1x14336:14336x4096 1t 18.49 vs 6.84 ms; P8 gap shrinks and can reverse for huge N due to DRAM bandwidth (1x8192 P8 6.53 vs 6.56 ms). JIT dumps confirm `jit_brgemm_kernel_t` vs `jit_brgemv_ir_kernel_t`. `brgemv_ir_supported` rejects transA at brgemv_ir.cpp:652 in v3.14.2. However upstream main already merged transA support (PR #5894) → duplicate; not selected.
5. **Primitive/JIT creation latency** ~0.47–1.01 ms cold vs ~1 µs tiny execution; cache-hit create ~7–16 µs. 7x13 dumps only one 2 KB JIT kernel; cost is dominated by runtime/JIT infrastructure, not a large number of kernels. Not selected for M1.

## I. Upstream related work (checked 2026-12-16/17)

- PR **#6316** (merged to rls-v3.14 2026-10-22, backport of **#6177**; commit `4380b17f6` "cpu: x64: matmul: limit threads for small f32 shapes on avx2"): added binary single-thread heuristic `prefer_single_thread_avx2_f32`; already in v3.14.2. Main still has same binary logic (verified raw main source). Open gap: intermediate thread counts.
- PR **#5894** (merged to main 2026-10-30, "x64: matmul: ir: implement transposed A case"): adds transA support to IR GEMV kernel. **Not in v3.14.2** (tag commit 2026-10-06); raw main `brgemv_ir.cpp` contains transA support. Consequently, optimizing plain-B GEMV transA on v3.14.2 would duplicate upstream main; rejected.
- PR **#6588/#6589/#6591/#6592** (open as of 2026-12-17): functional/performance gap closure and removal of Xbyak GEMV implementation (IR GEMV replacement). Confirms upstream is actively replacing the legacy GEMV path; avoid touching it.
- PR **#6671** (merged to main 2026-12-04, "cpu: x64: matmul: copy large plain f32 weights to reduce B traffic"; backports **#6717** rls-v3.14 and **#6718** rls-v3.15 merged): adds `tune_b_traffic` in `compute_blocking_heuristic_avx512` for plain f32 weights, **guarded by `bgmmc.isa == avx512_core`, `M in [64,1024]`, `N>256`, B > 4*L2**, enabling B copy and M-chunk/N_blk cost model. Verified on raw main: `use_buffer_b()` AVX2 branch is unchanged, `compute_blocking_heuristic_avx2_f32` has no B-traffic path. Our AVX2/f32 small-M/non-pow2 candidate is complementary (different ISA and M<64/non-pow2 regime), though conceptually related; must re-check upstream before/after M1.
- Issue **#1844** "Core utilization on heterogeneous architectures" (closed 2024): oneDNN maintainers state core selection is left to threading runtime/OS (TBB core types, numactl/affinity), not oneDNN; relevant risk for hybrid candidate 3.
- Other searches found no open AVX2-specific `tune_b_traffic` or stepwise matmul thread-count PR; `make`/CI work around small shapes (#6358 for RNN, #6462 conv small-ic) shows upstream interest in per-call overhead, but not this specific AVX2 matmul thread-count gap.

## J. Candidate optimization directions (≤3)

### Candidate 1 (Primary) — AVX2 f32 plain-weight small-M / non-pow2 B-traffic and blocking heuristic

| Item | Content |
|---|---|
| Name | AVX2 f32 plain-weight B-traffic/blocking strategy for small-M and non-pow2 N |
| Real problem | Plain `ab` f32 weights at small M are 1.3–2.5x slower than prepacked blocked (`any`) weights at P8; non-pow2 large N (4104/4112/4160) with `use_buffer_b=false` shows a 2.1–2.4x cliff (32x4096x4104: 3.98 vs 1.70 ms). `use_buffer_b` copies plain f32 B only for pow2 N (or N%8!=0 tail); AVX2 blocking heuristic ignores B-traffic/re-read cost. |
| Target files | `src/cpu/x64/matmul/brgemm_matmul_utils.hpp`, `src/cpu/x64/matmul/brgemm_matmul_utils.cpp` (config/heuristic only; existing copy-B kernel reused; no microkernel rewrite). |
| Target functions | `brgemm_matmul_conf_utils_t::use_buffer_b()` (hpp:372), `compute_blocking_heuristic_avx2_f32()` (cpp:1446), caller `init_brgemm_matmul_conf()` (cpp:1907; `use_buffer_b` at 2401, heuristic at 2580). |
| Call path | API → `cpu_matmul_list` → `brgemm_matmul_t<avx2>::pd_t::init` → `init_brgemm_matmul_conf` → `use_buffer_b` + `compute_blocking_heuristic_avx2_f32` → B buffer/tag/LDB setup → copy-B + BRGEMM kernels. |
| CPU | x86-64 AVX2+FMA (target i7-14650HX P/E; no AVX-512 required). |
| Workloads | f32 2D, batch=1, plain `ab` weights, small/medium M (2..128), large N/K incl. non-pow2 and tails; no exotic attrs/strides in initial scope. |
| Principle | Enable/cost-model copy-B to blocked thread-local buffer when direct plain-LDB traversal costs more than copy (non-pow2/large N, small M), and tune M_chunks/N_blk/K_blk to minimize B passes, cache misses and imbalance using existing per-core L2/L3 sizes. |
| Correctness risk | Existing copy/blocking paths are validated; risk is tail N_blk/wei_n_blk/stride updates and buffers sizes ordering in `init_brgemm_matmul_conf`; accumulation order per output unchanged (same K loop/kernel), but must verify reference tolerance and bitwise determinism. |
| Performance risk | Over-copying when B is small/cached or M large; regressions near thresholds or on shapes where direct plain-B was faster; must start narrow (f32, batch=1, plain B, static dims) with cost guard and full baseline regression matrix. |
| Upstream duplicate risk | Partial concept overlap with #6671/#6717/#6718, but those are `avx512_core` only and M 64..1024; AVX2 code path unchanged on main (verified 2026-12-16). Monitor PRs; do not touch AVX-512 path. |
| Complexity | Medium-low (heuristic + cost model in config; no new kernel). |
| Test plan | benchdnn correctness on M×N×K matrix (pow2/non-pow2/tails), tags/ab, strides, bias/post-ops checks; gtest matmul/GEMM; Debug+Release; bitwise determinism; all non-f32/blocked paths unaffected. |
| Regression plan | Same machine/compiler/scripts/masks; compare baseline vs candidate across full 21+ shapes at P8/ALL24/1t; assert no regression beyond noise; verify `gemm:jit:f32` and other ISA paths untouched. |
| Value | High: cache/traffic-aware optimization in the real dispatch/heuristic path, directly measurable in small-M/plain-weight GEMM workloads. |

### Candidate 2 (Secondary) — AVX2 f32 work-aware adaptive thread count for small/medium shapes

| Item | Content |
|---|---|
| Name | Work-aware stepwise thread-count selection for small/medium AVX2 f32 MatMul |
| Real problem | `prefer_single_thread_avx2_f32` selects either 1 or all 24 threads; unpinned 4–8 threads beat 24 by 1.2–2.0x on 64x64..128x128 shapes (e.g., 127x129x63 4.4 vs 9.0 µs), while 257x513 needs 24 (112.6 vs 146.6 µs at 8t). OpenMP team/barrier and chunk overhead plus hybrid placement dominate. |
| Target files | `src/cpu/x64/matmul/brgemm_matmul_utils.cpp`; consumption already via `bgmmc.nthr` in `brgemm_matmul.cpp:2011–2021,2688` (no change expected there). |
| Target functions | `prefer_single_thread_avx2_f32()` (cpp:1640) and caller at cpp:2573; blocking heuristic receives adjusted `bgmmc.nthr`. |
| Call path | Same as Candidate 1 (`init_brgemm_matmul_conf` → heuristic → exec `nthr_ = min(current, bgmmc.nthr)` → `parallel`). |
| CPU | x86-64 AVX2 f32; especially hybrid P/E OpenMP, also non-hybrid small shapes. |
| Workloads | Small/medium 2D f32 batch=1 static shapes where total work is limited (e.g., 64x64, 64x256, 127x129x63, 128x128); not large shapes needing all threads. |
| Principle | Replace 1-vs-nthr binary decision with cost-based selection among candidate thread counts (estimated cycles/overhead/work chunks/imbalance), before blocking heuristic so blocking matches chosen team size. |
| Correctness risk | Low: thread count changes output partition only; verify deterministic values across thread counts and compatibility with OpenMP/threadpool contexts and API thread count. |
| Performance risk | Medium: choosing too few threads hurts larger shapes (257x513) or non-hybrid CPUs; calibration and narrow guards required; no blanket cap. |
| Upstream duplicate risk | #6177/#6316 added binary single vs all only; main unchanged. Could overlap with future upstream thread-selection work; monitor. |
| Complexity | Low-medium (pure heuristic; no kernel changes). |
| Test/regression | Thread-count sweep pinned/unpinned; full baseline regression; correctness across thread counts; existing gtests/benchdnn. |
| Value | High small-shape latency and hybrid CPU relevance; clean demonstration of execution-strategy tuning. |

### Candidate 3 (Research only, deferred) — Hybrid P/E-aware OpenMP execution policy

| Item | Content |
|---|---|
| Name | Hybrid-aware execution policy (P/E-aware thread set or weighted work partition) for OpenMP f32 MatMul |
| Real problem | Default 24-thread OpenMP underperforms pinned P8 by 6–40% on compute-bound cases (128x128 0.0121 vs 0.0072 ms; 512x512 0.3049 vs 0.2717 ms; 4096² 182.3 vs 170.8 ms); E8 is ~1/3 throughput and P16 gives no material SMT gain. Unpinned fewer-thread runs can land on E-cores and perform worse. |
| Target files | `src/cpu/x64/platform.cpp` (hybrid topology), `src/cpu/x64/matmul/brgemm_matmul_utils.cpp` (thread/blocking config), possibly `src/common/dnnl_thread.hpp` or matmul-specific affinity helper. |
| Target functions | `platform::is_hybrid()`, Xbyak `CpuTopology` helpers; `init_brgemm_matmul_conf` / `execute_body` parallel setup. |
| Call path | Config/thread selection → `parallel()` in `execute_body`. |
| CPU | Hybrid Intel P/E with OpenMP runtime; platform-specific affinity APIs. |
| Workloads | Compute-bound medium/large f32 GEMM under default thread environment. |
| Principle | Detect efficiency classes, restrict/weight work to P cores (or weight by throughput) and align blocking accordingly; or document/provide optional affinity policy. |
| Correctness risk | Low mathematically; high concurrency risk (deadlocks/oversubscription with threadpool/TBB/nested regions). |
| Performance risk | High: OS scheduling/unpinned behavior, user affinity conflicts, portability, non-hybrid regressions; upstream issue #1844 leaves core selection to OS/runtime. |
| Upstream duplicate risk | No code in oneDNN; upstream design stance is runtime/OS responsibility; TBB core-type option exists. |
| Complexity | Medium-high. |
| Value | Large measured effect but risky and potentially out of library boundaries; keep as research backlog. |

Rejected duplicate candidate: GEMV M=1 plain-B legacy transA kernel optimization (upstream main PR #5894 already implements transA IR GEMV; open PRs #6588/#6589/#6591/#6592 complete migration).

## K. Recommended primary direction and rationale

**Candidate 1** is recommended. It has direct, reproducible timing evidence on the target machine and ISA (1.3–2.4x gap vs prepacked weights for small-M/plain-weight shapes; 2.1–2.4x cliff at non-pow2 N), roots in concrete current source heuristics (`use_buffer_b`, `compute_blocking_heuristic_avx2_f32`), requires only configuration/heuristic logic (no new kernels, low correctness risk), and targets an AVX2 gap that upstream main has not addressed (upstream #6671 only handles AVX-512, M>=64). Candidate 2 is a strong secondary/optional extension with low risk; Candidate 3 is deferred due to portability/design risk and upstream boundary.

## L. Expected source files and functions for M1 (primary)

- `src/cpu/x64/matmul/brgemm_matmul_utils.hpp`: `brgemm_matmul_conf_utils_t::use_buffer_b()` (line 372) and possibly helper methods for B-traffic cost/conditions.
- `src/cpu/x64/matmul/brgemm_matmul_utils.cpp`: `compute_blocking_heuristic_avx2_f32()` (line 1446), `init_brgemm_matmul_conf()` (line 1907; ordering around line 2401 `use_buffer_b`, line 2573 single-thread, line 2580 heuristic, and subsequent `wei_n_blk`/tag/LDB/buffer-size setup); reuse `platform::get_per_core_cache_size(2/3)` (`src/cpu/x64/platform.cpp:471`).
- No changes planned initially to `src/cpu/x64/brgemm/*` microkernels, `brgemm_matmul_copy_utils.cpp`, or non-x64 paths.
- Tests/validation: existing `tests/gtests/test_matmul.cpp`, `tests/benchdnn` inputs, and `scripts/project05` perf matrix; add narrow regression cases in M1 with review (do not alter existing test thresholds).

## M. Correctness risks and mitigation

- Changing `use_buffer_b`/blocking alters `N_blk`, `wei_n_blk`, `LDB`, `copy_B_wei_stride`, buffer sizes and tail kernels. Must verify ordering in `init_brgemm_matmul_conf`: `use_buffer_b` set at line 2401 before heuristic; after heuristic `wei_n_blk` is rounded up when `use_buffer_b` (lines ~2586–2602), B tag/layout updated, then `M_tail/N_tail/K_tail`, `LDB`, `buffer_b_per_thread_sz` computed. Any override in heuristic must occur before these derivations.
- Guard initial scope to f32, 2D/batch=1, plain `ab` B, static dims, default attributes (no post-ops/scales/zp/strides/bias) to avoid interacting with unusual paths; extend only after validation.
- Numerical behavior: tiling/copying changes data location, not K accumulation order within a BRGEMM kernel; repeated executions must be bitwise deterministic; compare against benchdnn reference per datatype tolerance (do not loosen tolerances). Verify tails: N around block boundaries (e.g., 4096, 4100, 4104, 4112, 4160, 63, 65, 127, 129), M tails, K tails; also 1t/P8/ALL24 across thread counts.
- Regression tests: `test_matmul`, `test_gemm_f32`, benchdnn correctness (`test_matmul_smoke`, `shapes_2d`, added cases), Debug+Release, memory/debug checks not altered.
- Ensure other layouts (`ba`, blocked `any`, transposed A) and other dtypes/ISAs are untouched; copy-B fallback remains available.

## N. Performance risks and mitigation

- Over-enabling copy-B on shapes where direct plain-B read is faster (small B / L2-resident; large M where packing amortizes differently) can regress. Mitigation: cost model with B size vs per-core L2/L3, M, N, alignment; narrow guards; test both copy and non-copy edges; compare full baseline shapes.
- Blocking changes can alter thread imbalance and cache reuse on non-hybrid CPUs and under different thread counts (1t/P8/ALL24). Mitigation: preserve existing heuristic as fallback; only override when cost clearly lower; test multiple thread counts; measure medians of 3 processes.
- Measurement noise on this laptop: use same scripts/masks, no concurrent heavy work, report min/avg/median/range; avoid claiming small differences without repeats.
- Upstream evolution: #6671 family may later extend to AVX2; document overlap and re-check before implementation/commit.
- Do not modify global threading behavior or add global state/caching in candidate 1.

## O. M1 implementation recommendations

1. Re-confirm scope and correctness contract in writing before editing; keep m0 baseline untouched.
2. In `init_brgemm_matmul_conf`/`compute_blocking_heuristic_avx2_f32`, add a narrow AVX2 f32 plain-B cost path: condition on f32, `!is_gemv`, `batch==1`, static dims, plain `ab` B, default attrs, `isa==avx2`, `B_strides[1]` overflow guard; compute B bytes (`K*N*b_dt_sz`) and L2/L3 shares via `platform::get_per_core_cache_size`; decide copy-B enablement and M_chunks/N_blk/K_blk cost; ensure all downstream fields consistent (`wei_n_blk`, `update_and_check_B_tag`, `copy_B_wei_stride`, buffer sizes).
3. Keep changes minimal: no new microkernel, no new global cache, no changes to AVX-512 path or other primitives; reuse existing copy-B JIT kernel.
4. Validate correctness first (Debug + Release gtests, benchdnn reference/tolerance/bitwise, tail/irregular matrix, all original tags/paths), then benchmark baseline vs candidate with pinned P8/ALL24/1t, 3 processes, same shape matrix; include failure cases and report honestly.
5. If candidate 1 is stable and time remains, evaluate candidate 2 independently (separate patch/measurement). Avoid combining changes before individual attribution.
6. Update `PROJECT_STATE.md` and evidence at end of M1; do not commit/push without review.

## P. Current blockers

- No fatal blockers for local M1 work. Environmental limits: no Linux/WSL distribution (MSVC-only), no hardware PMU/ETW (non-admin), no functional Python, no objdump/readelf (JIT dump disasm requires external tool), MSVC OpenMP 2.0 without affinity binding.
- Personal GitHub fork/`origin` not created (no `gh`/credentials; account not resolvable) — await user/authorization for remote fork if required.
- Upstream is actively changing main (GEMV IR replacement PRs #6588/#6589/#6591/#6592; AVX-512 B-traffic backports #6717/#6718); keep all work pinned to v3.14.2 and re-check duplicate risk at M1.

## Q. Conclusion

M0 achieved a fixed, reproducible upstream baseline (oneDNN `v3.14.2`, commit `4db28466...` with full history), a working MSVC CPU-only Release/Debug build with benchdnn and gtests, verified correctness on official and targeted cases, an evidenced source-level execution path (`brg_matmul:avx2`), and a credible wall-clock performance baseline across small/medium/large/irregular/batched shapes, thread counts, P/E affinities, and plain vs prepacked layouts. Hardware PMU profiling was unavailable in this environment; limitations are explicitly recorded and no counters were fabricated.

Two source-backed, non-duplicate optimization candidates are ready for M1; the recommended primary direction is the AVX2 f32 plain-weight small-M/non-pow2 B-traffic and blocking heuristic (Candidate 1). **Gate: PASS — READY FOR M1**, subject to architecture review and explicit M1 authorization before any oneDNN core modification.
