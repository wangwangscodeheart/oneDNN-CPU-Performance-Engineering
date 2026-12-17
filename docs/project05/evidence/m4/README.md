# PROJECT 05 M4 Evidence Index

All M4 evidence was produced on 2026-12-17 on the fixed oneDNN v3.14.2 host
(`4db284662a37cf46401655b5ee99391d9de52c00`), branch `project05/main`,
Windows/MSVC Release (plus Debug/ASan for regression), OpenMP vcomp 2.0, MSVC 19.44.
No hardware PMU/perf counters are available; copy calls/bytes are software kernel
counts, not hardware DRAM/cache traffic. Full report:
`docs/project05/PROJECT05_M4_PERFORMANCE_AUDIT.md`.

## Layout

- `datasets/FREEZE_MANIFEST.md` — Discovery/Holdout/Final Regression shape-list
  hashes and freeze timestamp (2026-12-17T11:59:17Z, before Candidate B design).
- `build/` — configure/build logs for U/A/B Release benchdnn, probes, Debug/ASan
  rebuilds, and `binary_sha256_*.txt`. Binary source mapping:
  - U: `D:\_w05_m4_u` @ `4db284662a37cf46401655b5ee99391d9de52c00`,
    `build/m4-u-release`.
  - A: `D:\_w05_m4_a` @ `b0a357a25dddba1986ab241477d6f8293cd1a7f3`,
    `build/m4-a-release`.
  - B: working tree at `f5bbea8b63fac3cc7512b785fde489a1b649a205` (plus tools)
    `build/m4-b-release`; oneDNN verbose version stamp in m4-b-release shows
    pre-commit HEAD `f44af7faf6` because the build was configured before the B
    commit; policy behavior verified by `avx2_f32_plain_b_copy:*` diagnostics.
  - `build/win-release`, `build/win-debug`, `build/win-asan` were rebuilt from the
    B source for upstream/ASan regression (their verbose version stamp reflects
    the original configure-time commit; refreshed DLLs copied into test dirs).
- `model/`
  - `model_m4_config.csv` — A config/copy model for Final Regression shapes at
    1t/T4/P8/ALL24/E8 (blocking, chunks, LDB, copy calls/bytes, scratchpad).
  - `model_m4B_config.csv` — Candidate B decision/config model (hit vs fallback).
  - `m4_variant_eval.csv`, `variant_eval_console.txt` — Discovery-only comparison
    of variants V1/V2/V3.
  - `final_joined_P8.csv`, `final_joined_ALL24.csv` — complete 92-shape final
    matrix joined with U/A/B measurements and B decisions.
  - `final_summary_console.txt` — aggregate statistics by set (target, validation,
    holdout, ENABLE/FALLBACK/OUT_OF_DOMAIN, non-target).
- `perf/`
  - `summary_m4_phasec_{P8,ALL24}.txt` + `perf_m4_phasec_*` — fresh U vs A
    7-pair negative/boundary reproduction.
  - `summary_m4_phasee_*` + `perf_m4_phasee_*` — U vs A thread/affinity isolation.
  - `summary_m4_final_B_*`, `summary_m4_final_A_*` + raw CSV/logs — 5-pair full
    92-shape final matrices at P8 and ALL24.
  - `summary_m4_final_B7_{P8,ALL24}.txt` — 7-pair U vs B negative/boundary set.
  - `summary_m4_fallback_check_ALL24.txt`, `summary_m4_noise_UU_ALL24.txt` —
    9-pair fallback same-path check and U-vs-U noise floor.
  - `summary_m4_fb_*`, `summary_m4_nt_*`, strided summaries/targeted 9-pair
    rechecks — single-shape noise/outlier confirmations.
  - `summary_m4_strided_*` + `m4_strided_*` — holdout plain-stride cases (U vs A/B).
  - `phaseF_coldwarm*.log`, `phaseF_lifecycle*.log`, `phaseF_prepacked*.log` —
    cold/flush/rotation/weight-change, primitive creation/cache, prepacked
    lifecycle (m1_probe/m4_probe).
- `regression/`
  - `correctness/` — M3 correctness suite rerun on B (probes, modes, benchdnn
    descriptor/attribute parity, config matrix, PD thread sweep, M_chunks).
  - `memory/` — guard pages/canaries/user scratchpad/unaligned on B (82 rows).
  - `concurrency/` — independent/shared-scratchpad concurrency on B (7 cases).
  - `asan/` — ASan artifact/negative control/probe/benchdnn on B.
  - `upstream/` — gtests test_matmul/test_gemm_f32 Release+Debug, api-c, ctest,
    benchdnn smoke/shapes_2d/bitwise/Debug samples on B.
  - `regression_m4_reg_b_*.csv`, `regression_console_*.log`,
    `regression_all_B.log` — M2 36-case x 6-config regression matrix on B.
- `scripts/project05/run_m4_config_model.ps1`,
  `scripts/project05/evaluate_m4_variants.ps1`,
  `scripts/project05/summarize_m4_final.ps1` — model/eval/summary helpers.
- `scripts/project05/run_m4_cross_platform_template.sh` — unexecuted POSIX
  reproduction template (no Linux distro on reference host).

## Re-run commands (from workspace root)

```powershell
# Config/decision model
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\run_m4_config_model.ps1 `
  -ShapesFile (Resolve-Path scripts\project05\m4_shapes_regression.txt).Path `
  -CandProbe (Resolve-Path build\tools\m4-probe-b\Release\m2_probe.exe).Path `
  -BaseProbe (Resolve-Path build\tools\m4-probe-u\Release\m2_probe.exe).Path `
  -OutCsv (Join-Path (Get-Location) docs\project05\evidence\m4\model\model_m4B_config.csv)

# Final paired matrix (U vs B, P8), then summarize
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\run_m2_ab_bins.ps1 `
  -BaseBenchdnn build\m4-u-release\tests\benchdnn\Release\benchdnn.exe `
  -CandBenchdnn build\m4-b-release\tests\benchdnn\Release\benchdnn.exe `
  -ShapesFile scripts\project05\m4_shapes_final_matrix.txt `
  -OutDir docs\project05\evidence\m4\perf -TagPrefix m4_final_B_P8 -ConfigName Final_B_P8 `
  -Pairs 5 -MaxMs 100 -Threads 8 -Mask 0x5555
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\summarize_m2_ab.ps1 `
  -OutDir docs\project05\evidence\m4\perf -TagPrefix m4_final_B_P8
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\summarize_m4_final.ps1

# B regression suite
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\run_m3_correctness.ps1 `
  -Probe build\tools\m4-probe-b\Release\m2_probe.exe `
  -BaselineProbe build\tools\m4-probe-u\Release\m2_probe.exe `
  -CandidateBench build\m4-b-release\tests\benchdnn\Release\benchdnn.exe `
  -BaselineBench build\m4-u-release\tests\benchdnn\Release\benchdnn.exe `
  -OutDir docs\project05\evidence\m4\regression\correctness
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\run_m3_memory_safety.ps1 `
  -Probe build\tools\m4-probe-b\Release\m2_probe.exe -OutDir docs\project05\evidence\m4\regression\memory
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\run_m3_concurrency.ps1 `
  -Probe build\tools\m4-probe-b\Release\m2_probe.exe -OutDir docs\project05\evidence\m4\regression\concurrency
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\run_m3_asan.ps1 `
  -OutDir docs\project05\evidence\m4\regression\asan
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\run_m3_upstream.ps1 `
  -OutDir docs\project05\evidence\m4\regression\upstream
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\run_m2_regression.ps1 `
  -Benchdnn build\m4-b-release\tests\benchdnn\Release\benchdnn.exe `
  -OutDir docs\project05\evidence\m4\regression -TagPrefix m4_reg_b_P8 -Threads 8 -Mask 0x5555
```
