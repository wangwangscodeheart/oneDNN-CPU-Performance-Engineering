# PROJECT 05 M3 Evidence Index

All M3 evidence was produced on 2026-12-17 on the fixed oneDNN v3.14.2 baseline
(`4db284662a37cf46401655b5ee99391d9de52c00`), branch `project05/main`, Windows/MSVC
Release/Debug/ASan builds. No upstream tests were modified. No hardware PMU/perf counters
are available; all copy counts/bytes are software kernel counts, not DRAM/cache traffic.

Unified report: `docs/project05/PROJECT05_M3_HARDENING.md`.

## Layout

- `correctness/` (`scripts/project05/run_m3_correctness.ps1`)
  - `correctness_probe.log`, `correctness_probe.csv` — FP64 reference probes for predicate
    boundaries, tails, large legal shapes, subnormal/non-finite modes, baseline parity,
    non-zero offset pre-existing limitation, and M_chunks reference shapes.
  - `correctness_modes.csv` — numerical value modes 4..11 on three representative shapes.
  - `correctness_benchdnn.csv` — 36 descriptor/attribute boundary cases, candidate vs
    baseline status/implementation parity and expected new-policy hit/fallback.
  - `correctness_config.csv` — configuration/scratchpad contract matrix (7 shapes x 5
    thread/affinity configurations).
  - `correctness_threads.csv` — same-PD execution across thread counts
    (created at 24 / 8 / tail shape), plus `summary_correctness.txt`.
- `memory/` (`scripts/project05/run_m3_memory_safety.ps1`)
  - `memory_safety.log`, `memory_safety.csv` — 66 guard-page cases (A/B/C x end/start x
    tails/M_chunks/threads/padded strides), 3 unaligned-pointer cases, 10 user-managed
    scratchpad guard cases; `summary_memory_safety.txt`.
- `concurrency/` (`scripts/project05/run_m3_concurrency.ps1`)
  - `concurrency.log`, `concurrency.csv` — independent primitives (library scratchpad,
    per-thread creation/execution) and shared primitive with distinct user scratchpads,
    including bounded multithreaded inner OpenMP configurations; `summary_concurrency.txt`.
- `asan/` (`scripts/project05/run_m3_asan.ps1`)
  - `summary_asan.txt` — artifact/instrumentation check, negative control, ASan probe and
    ASan benchdnn sample results.
  - `negative_control_*.json/log` — minimal C++ clean/heap-buffer-overflow control
    (source outside oneDNN core: `tools/project05/asan_negative_control/`).
  - `asan_probe_runs.log`, `asan_benchdnn_sample.log`, build/configure logs and
    `asan_probe_configure.log`/`asan_probe_build.log`.
- `upstream/` (`scripts/project05/run_m3_upstream.ps1`)
  - `summary_upstream_m3.txt`, `upstream_m3.csv`; gtest/api-c/ctest logs; benchdnn smoke
    (candidate + baseline), `smoke_mistrusted_m3.txt`, shapes_2d, bitwise, Debug samples.
- `regression/` — M2 216-case regression matrix rerun for M3 (36 cases x 6 configurations)
    using `scripts/project05/run_m2_regression.ps1`; `regression_m3_reg*.csv`, raw per-case
    logs; console summary `docs/project05/evidence/m3/run_regression_all.log`
    (all six configurations: `ALL PASS: 36 cases`).
- `perf/` (`scripts/project05/run_m3_adverse_perf.ps1`)
  - `summary_perf_G1.txt`/`model_perf_G1.csv` — ALL24 adverse sample controlled 7-pair
    sweep across 1t/T4/P8/P16/ALL24/E8/MIX16.
  - `summary_perf_G2.txt`/`model_perf_G2.csv` — small-M 2/4/8/16/32 x 4096x4104 P8/ALL24.
  - `summary_perf_G3.txt`/`model_perf_G3.csv` — 256x4096x4104 M_chunks 1/2/4/7/8 across
    threads plus K/N variants; copy calls/bytes model and M1 diagnostic counters.
  - `summary_perf_G4.txt`/`model_perf_G4.csv` — independent validation set (10 shapes,
    P8/ALL24) and outside-domain controls; boundary check `boundary_check/`.
  - `diag_copy_counters.txt` — independent M1 diagnostic worktree counters
    (`ONEDNN_M1_DIAG=1 ONEDNN_M1_COPYB_MODE=policy`) confirming formula counts.
  - raw per-pair/per-variant benchdnn logs `perf_m3_*_b*.log`, `perf_m3_*_c*.log` and
    paired CSVs `perf_m3_*.csv`.
- `run_*_console.log` — console output of each script run.

## Re-run commands (from workspace root)

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\run_m3_correctness.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\run_m3_memory_safety.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\run_m3_concurrency.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\run_m3_asan.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\run_m3_upstream.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\run_m3_adverse_perf.ps1 -Section G1
# ... -Section G2 / G3 / G4 or -Section all
```
