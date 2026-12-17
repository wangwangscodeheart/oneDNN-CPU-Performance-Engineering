# AGENTS.md — PROJECT 05 (老五) oneDNN CPU Performance Engineering

## Project identity

- Project: PROJECT 05, internal codename 老五.
- Workspace: `D:\oneDNN-CPU-Performance-Engineering`.
- Upstream base: `https://github.com/uxlfoundation/oneDNN` (oneDNN, UXL Foundation).
- Purpose: CPU microarchitecture-aware performance engineering on a real open-source CPU computing library. Final target is a substantive enhancement of the x86-64 CPU MatMul/GEMM execution path, with credible correctness and performance evidence.
- Not a from-scratch GEMM project, not a oneDNN API demo, not a GPU project, not a benchmark-only project.

## Repository boundary and upstream provenance

- The workspace root is a oneDNN checkout/fork with complete upstream Git history.
- Fixed upstream version for all comparisons:
  - Tag: `v3.14.2`
  - Commit SHA: `4db284662a37cf46401655b5ee99391d9de52c00`
  - Local branch: `project05/main`
  - Remote `upstream`: `https://github.com/uxlfoundation/oneDNN.git`
  - Note: upstream `CMakeLists.txt` still sets `PROJECT_VERSION "3.14.1"` at this tag; `ONEDNN_VERBOSE` prints `v3.14.1 (commit 4db28466...)`. This is an observed upstream tag detail, not a local modification.
- Preserve `LICENSE`, copyright headers, contributor history, `THIRD-PARTY-PROGRAMS`, and third-party licenses.
- No personal GitHub fork/`origin` has been created: local environment has no `gh`, no GitHub credentials, and GitHub account `wangwang654321` is not resolvable. Do not claim a fork exists until one is actually created.
- Do not operate on other project directories (老大/老三/老六).
- Do not modify upstream core implementation during M0. M1/M2 changes require explicit stage authorization.

## Architectural facts (fixed version)

- Effective x64 ISA on this machine: `avx2_vnni` ("Intel AVX2 with Intel DL Boost"); AVX-512 and AMX are not available (CPUID probe in `docs/project05/evidence/cpu_probe.txt`).
- FP32 MatMul dispatches to `brgemm_matmul_t<avx2>` and reports implementation `brg_matmul:avx2` even when effective ISA is `avx2_vnni`; VNNI is not used for FP32 compute.
- Main dispatch chain: `dnnl_matmul_primitive_desc_create` → `matmul_desc_init` → engine implementation list → `src/cpu/matmul/cpu_matmul_list.cpp:get_matmul_impl_list` → `src/cpu/x64/matmul/brgemm_matmul.*` → `init_brgemm_matmul_conf` → `brgemm_matmul_utils.hpp:use_buffer_b` / `compute_blocking_heuristic_avx2_f32` → JIT BRGEMM/copy kernels (`brgemm_kernel_create`, Xbyak/IR) → `execute_body` → `parallel()`.
- Hybrid topology on this laptop: 8 P-cores (2 SMT threads each, logical 0–15) + 8 E-cores (logical 16–23), 30 MB L3, 2 MB L2 per P-core, 4 MB L2 shared by 4 E-cores.
- Upstream-main related work to check before starting M1: PR #5894 (GEMV transA IR, already merged to main, not in v3.14.2); PR #6671/#6717/#6718 (AVX-512 plain f32 B traffic, merged/backported after v3.14.2); open PRs #6588/#6589/#6591/#6592 (GEMV IR gap closure); PR #6177/#6316 (binary thread limit for small AVX2 f32). Details in `docs/project05/PROJECT05_M0_REPORT.md` section I.

## Build and test environment (local)

- OS: Windows 11 Home (10.0.26300), Lenovo Legion Y7000P IRX9 (83DG), i7-14650HX, 16 GB DDR5.
- WSL2 kernel 2.6.3 is installed, but **no Linux distribution** is registered (`wsl -l -v` empty). Do not assume GCC/Clang/perf/GDB/objdump/readelf exist.
- Active toolchain: Visual Studio 2022 Community 17.14.37 (`D:\新言的vs2022`), MSVC 19.44.35228, Windows SDK 10.0.26100.0, CMake 4.4.2, Ninja 1.13.2, Git 2.55.0.
- Python is not installed (Windows Store stub exits 9009). Scripts use PowerShell 5.1; run `.ps1` files with `powershell.exe -NoProfile -ExecutionPolicy Bypass -File <script>` (do not weaken machine execution policy).
- Release build: `build/win-release` (CMake VS 2022 x64 generator, `CMAKE_BUILD_TYPE=Release`, `ONEDNN_BUILD_TESTS=ON`, `ONEDNN_BUILD_EXAMPLES=OFF`, `ONEDNN_GPU_RUNTIME=NONE`, `ONEDNN_CPU_RUNTIME=OMP`, `ONEDNN_LIBRARY_TYPE=SHARED`).
- Debug build: `build/win-debug` (same options, `CMAKE_BUILD_TYPE=Debug`).
- Tooling binaries:
  - `build/win-release/tests/benchdnn/Release/benchdnn.exe` (run from `build/win-release/tests/benchdnn` so `inputs/` resolves)
  - `build/win-release/tests/gtests/Release/test_matmul.exe`, `test_gemm_f32.exe`
  - `build/win-debug/...` analogues
- PMU/perf counters are unavailable on this host (no `perf`, non-admin, WSL distro missing; Windows ETW/xperf requires elevation; `benchdnn` Windows timer has `ticks_now()==0`). Never fabricate cycles/IPC/cache-miss counters. Use wall-clock timing, affinity masks, CPUID/topology, JIT dumps, and source analysis; state limitations explicitly.

## Development and performance rules

- Follow: Baseline → Profiling → Bottleneck Identification → Optimization Hypothesis → Implementation → Correctness Validation → Re-benchmark → Regression Analysis.
- Do not set a target speedup first and chase data. Report failed optimizations honestly.
- Keep modifications minimal and upstream-style. No global state or hidden cache unless explicitly designed, reviewed, and tested.
- Do not weaken or delete upstream tests or checks. Do not hardcode machine-specific results into the library.
- Correctness: compare against reference; define tolerance per data type and check extreme/tail/irregular/boundary cases; do not silently loosen tolerances. FP32 need not be bitwise equal to reference, but repeated same-config executions and thread counts should be deterministic unless documented.
- Performance experiments:
  - Same machine, compiler, ISA, workload, thread count, affinity, and measurement method for baseline and candidate.
  - Use `benchdnn --mode=P` (one unmeasured warm-up run, then time-based loop) and/or fixed independent probes; report min and avg, at least 3 independent processes, median and range.
  - Always pin affinity at process level for P/E and thread-count experiments; `OMP_NUM_THREADS` controls MSVC OpenMP (vcomp, OpenMP 2.0). Use masks in `scripts/project05/run_baseline.ps1` (`1t=0x1`, `P4=0x55`, `P8=0x5555`, `P16=0xFFFF`, `E8=0xFF0000`, `ALL24=0xFFFFFF`, `U*` unpinned).
  - **Do not run performance benchmarks concurrently with other CPU-heavy commands**; concurrent runs distort timing.
  - Save raw logs/CSV in `docs/project05/evidence/`; record exact commands.
- Keep `PROJECT_STATE.md` updated at the end of each stage. Prefer updating existing docs over generating many reports.

## Phase gates

- M0 (done, awaiting review): takeover, environment, fixed baseline, build/tests, source path, baseline perf, bottleneck/duplicate checks, candidates. No oneDNN core changes.
- M1/M2 (not yet authorized): only after architecture review and explicit M1 authorization. Candidate 1 is the recommended primary direction; see `docs/project05/PROJECT05_M0_REPORT.md` sections J–O.
- Prohibited without explicit authorization: modifying oneDNN core computation in M0, implementing candidates early, editing upstream tests to reduce validation, force-push, rewriting Git history, touching other project directories, BIOS/system security changes, installing large system components.
