# evidence/m1 — index (PROJECT 05 M1)

All runs are local Windows 11 / MSVC 19.44 Release / f32 `ab/ab/ab` / benchdnn `--mode=P` unless noted.
Final paired policy conclusions use `summary_m1_ab.txt` (5 alternating base/candidate pairs, P8 mask 0x5555).
No hardware PMU counters are available on this host; diagnostic `M1DIAG` numbers are software kernel counts.

## Primary evidence (use these)

- `summary_m1_ab.txt` + `perf_m1_ab.csv` + `perf_m1_ab_*_pair*.log`: final interleaved A/B baseline vs policy guard (5 pairs, P8); target speedups 1.11–2.97x, controls ~1.00x.
- `correctness_policy.txt`, `correctness_variants.txt`: benchdnn reference correctness for policy/forced-copy/M_chunk variants.
- `diag_baseline_p8.txt`, `diag_policy_p8.txt`, `exp_worktree_diff.patch`: isolated worktree diagnostic configuration/copy/BRGEMM counters and exact experimental diff.
- `summary_lifecycle.txt` + `lifecycle_probe_p8_raw.txt`: fair plain vs prepacked create/reorder/exec/reuse cost probe.
- `summary_thread_cause.txt` + `perf_m1_thread_cause.csv`: controlled P4/P8/P16/E8/MIX16/ALL24 cause sweep.
- `summary_copy_decision.txt`, `summary_bpolicy_map.txt`, `summary_boundary.txt`, `summary_bpolicy.txt`, `summary_copyoff.txt`: forced direct-vs-copy decision map and guard boundary evidence.
- `summary_mchunk.txt`, `blocking_sensitivity.csv`: blocking/M_chunk ablations.
- `cache_state.txt`: cold (64 MB flush) vs warm probe.
- `summary_policy_threads.txt`: preliminary 1t/P8/ALL24 policy check (noisy sequential; M2 will re-run paired).
- `upstream_check_m1.txt`: upstream main/PR/SHA overlap check.

## Diagnostic/superseded (do not use for headline numbers)

- `summary_policy_final.txt` and sequential `summary_policy_valset.txt` / `perf_m1_final_*`: sequential base then policy; showed ~3–6% global drift on unchanged paths (thermal/background), superseded by interleaved `summary_m1_ab.txt`.
- `summary_policy_threads.txt` / `perf_m1_polthr_*`: 3-rep sequential, high direct-path variance; use only directionally.
- `perf_m1_final_base/policy_*`, `perf_m1_policy_*`, `perf_m1_bpolicy_*`, `perf_m1_map_*`, `perf_m1_dec_*`, `perf_m1_copyoff*`, `perf_m1_bnd_*`, `perf_m1_mchunk_*`: raw logs for corresponding sweeps.

## Tooling

- `tools/project05/m1_probe` (`lifecycle`, `cache`, `single` modes).
- `scripts/project05/run_m1_ab.ps1` (interleaved paired A/B runner), `scripts/project05/m1_shapes_*.txt` (shape lists).
- Experiment worktree: `D:\_w05_m1_exp` (detached `4db284662a`); not part of the formal branch.
