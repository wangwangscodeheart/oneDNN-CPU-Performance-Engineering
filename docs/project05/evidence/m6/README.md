# PROJECT 05 M6 Evidence Index

All M6 evidence was produced on 2026-12-17 on the fixed oneDNN v3.14.2 host
(i7-14650HX, Windows 11, MSVC 19.44 Release/Debug, OpenMP vcomp 2.0, `avx2_vnni`).
No hardware PMU/perf counters are available; copy calls/bytes are software
configuration counts, not hardware DRAM/cache traffic.

Final business source: `fd6b6179b3ee2210dae53923f2f4c73b37d9fd5b`
(`src/cpu/x64/matmul/brgemm_matmul_utils.cpp` +172/-0 vs upstream
`4db284662a37cf46401655b5ee99391d9de52c00`).
Final Release DLL SHA256: `308D1BBF849CC989DEF3FD871849540C4AA6757E408D5DCCBBF7AEF5B31F4903`.
Final Debug DLL SHA256: `09639C8BCA0C002387E34B130CC0EA6179A754733995A36E2C469ABD4A1B3082`.
Baseline clean upstream DLL used in M6 perf retest: `m4-u-release` SHA256
`B2A39E81840FDBD61773429021015AB6C31BC2099EBB36525E5971A0310669C2`.

## Layout

- `rebuild_release.log`, `rebuild_debug.log` - final-source builds (Release incremental, Debug rebuilt with M5-01).
- `test_matmul_release.log`, `test_matmul_debug.log` - 47 passed / 17 skipped / 0 failed each.
- `test_gemm_f32_release.log`, `test_gemm_f32_debug.log` - 117 passed / 2 skipped / 0 failed each.
- `api_c_release.log`, `api_c_debug.log` - exit 0.
- `benchdnn_smoke_release.log` - final-source smoke: `32x2048:2048x2304` (ENABLE) and `512x2048:2048x2304` (non-domain), 2 passed.
- `regression/correctness/` - final-source correctness suite: 43 probe records (41 PASS, 2 DOCUMENTED upstream offset; 59 probe cases summary), 24/24 numerical modes (max tol ratio 0.00768894), 38/38 benchdnn parity ok, 35 config rows, 12 thread-sweep rows; console summaries.
- `regression/memory/` - final-source guard/canary/unaligned/user-scratchpad: 82/82 PASS.
- `regression/concurrency/` - final-source concurrency: 7/7 scenarios PASS, 20/20 workers PASS.
- `model_final_config.csv` - final-source config/decision model for 92 shapes x P8/ALL24; compared to M4 `model_m4B_config.csv`: 184/184 rows exact match (0 mismatches).
- `cacheunknown_build.log`, `cacheunknown_config_control.log`, `cacheunknown_config_target.log`, `cacheunknown_reference_target.log`, `cacheunknown_config_neg.log` - temporary diagnostic worktree simulation of cache-unknown fallback (test-only level-3 cache query override; not committed): control ENABLE scratchpad 2102528; unknown fallback scratchpad 5248 (=clean baseline), reference PASS.
- `perf/` - final-source targeted paired perf retest (11 shapes P8 and ALL24, 5 pairs; 9-pair single negative ALL24): raw per-pair logs, CSVs, summaries, console logs.
- `demo/` - actual demo output `demo_results.txt`; `demo_run_console.log` - build/run console.
- `test_matrix.csv` - unified 20-row test matrix with purpose/command/source/expected/actual/evidence/limits and PASS/FAIL/SKIP/MISTRUSTED/UNIMPLEMENTED/DOCUMENTED counts.
- `../m4/` and `../m5/` historical evidence preserved; M4 frozen raw CSVs/logs are the source for the 92-shape matrix (source version `f5bbea8b63`, config-equivalent to final on 184/184 rows); M5 referenced smoke log was absent and is superseded by `benchdnn_smoke_release.log`.

## Key commands

```powershell
# Final builds (paths relative to repo root)
cmake --build build/win-release --config Release
cmake --build build/win-debug --config Debug

# Final-source tests
.\build\win-release\tests\gtests\Release\test_matmul.exe --gtest_brief=1
.\build\win-release\tests\gtests\Release\test_gemm_f32.exe --gtest_brief=1
.\build\win-release\tests\Release\api-c.exe
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\run_m3_correctness.ps1 `
  -Probe build\tools\m2-probe-final\Release\m2_probe.exe `
  -BaselineProbe build\tools\m2-probe-baseline\m2_probe.exe `
  -CandidateBench build\win-release\tests\benchdnn\Release\benchdnn.exe `
  -BaselineBench build\baseline-v3.14.2\benchdnn.exe `
  -OutDir docs\project05\evidence\m6\regression\correctness
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\run_m3_memory_safety.ps1 `
  -Probe build\tools\m2-probe-final\Release\m2_probe.exe -OutDir docs\project05\evidence\m6\regression\memory
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\run_m3_concurrency.ps1 `
  -Probe build\tools\m2-probe-final\Release\m2_probe.exe -OutDir docs\project05\evidence\m6\regression\concurrency

# Final-source targeted perf retest (run alone; no concurrent heavy commands)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\run_m2_ab_bins.ps1 `
  -BaseBenchdnn build\m4-u-release\tests\benchdnn\Release\benchdnn.exe `
  -CandBenchdnn build\win-release\tests\benchdnn\Release\benchdnn.exe `
  -ShapesFile scripts\project05\m6_shapes_retest.txt -OutDir docs\project05\evidence\m6\perf `
  -TagPrefix m6_retest_P8 -ConfigName M6_Final_P8 -Pairs 5 -MaxMs 100 -Threads 8 -Mask 0x5555
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\summarize_m2_ab.ps1 `
  -OutDir docs\project05\evidence\m6\perf -TagPrefix m6_retest_P8

# Demo
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\run_demo.ps1 `
  -OutDir docs\project05\evidence\m6\demo
```

See `docs/project05/DELIVERY_REPORT.md`, `docs/project05/PERFORMANCE.md` section 15,
and `docs/project05/evidence/m6/test_matrix.csv` for full results and limitations.
