# PROJECT_STATE.md

## Current stage

- Stage: **M5 complete — awaiting M6 authorization**.
- Gate result: **PASS — READY FOR M6 PUSH/TAG DECISION** (requires explicit authorization; not performed in M5). M5 final source audit (100% of autonomous core source reviewed), P3 robustness fix (M5-01 cache-unknown fallback), correctness tests (test_matmul 47/47, test_gemm_f32 117/117, benchdnn smoke 2/2), Phase F performance recomputation from raw CSVs (P8 median 1.1305x, ALL24 median 1.1165x; ENABLE thresholds met; all regressions out-of-domain), and acceptance reporting complete. See `docs/project05/PROJECT05_M5_FINAL_AUDIT.md` and `docs/project05/audit/FINAL_ACCEPTANCE_SUMMARY.json`.
- Formal branch `project05/main`: M4 core commit `f5bbea8b63fac3cc7512b785fde489a1b649a205` (Candidate B) touches only `src/cpu/x64/matmul/brgemm_matmul_utils.cpp` (+166/-0 vs fixed upstream; M4 +116/-12). No blocking/JIT/API/ABI changes, no shape blacklists, no product-name checks. All commits local-only; nothing pushed; no Release tag.
- Mechanism (authoritative): within the verified AVX2 FP32 Plain-Weight MatMul applicability domain, actively enable the existing B-copy/B-buffer compute path, now gated by a cache-resident/copy-amortization/oversubscription cost condition: when the plain-B span fits the estimated last-level cache (`get_per_core_cache_size(3)*hardware_concurrency()`), require `q = FLOPs / copy_bytes >= 8`, doubled to `>= 16` when `nthr > get_num_cores()`. When declined (or cache info unavailable), the upstream direct plain-B path is preserved (`use_buffer_b` false, LDB/blocking/scratchpad identical to U). The change adds software copy traffic/per-thread scratchpad/creation JIT cost; it is not a new microkernel/JIT/blocking rewrite.
- Environment limitations unchanged: Windows/MSVC only, no Linux/WSL distro, no hardware PMU/perf counters, no GCC/Clang/UBSan/TSan/TBB; cross-hardware performance claims unsupported. `scripts/project05/run_m4_cross_platform_template.sh` is an unexecuted POSIX template for future independent verification.

## Repository state

- Workspace: `D:\oneDNN-CPU-Performance-Engineering`.
- Upstream: `https://github.com/uxlfoundation/oneDNN.git`; fixed baseline tag `v3.14.2`, commit `4db284662a37cf46401655b5ee99391d9de52c00`.
- Local branch: `project05/main`; upstream history preserved; no force push/rewrite.
- Remotes:
  - `upstream` = `https://github.com/uxlfoundation/oneDNN.git` (not modified)
  - `origin` = `git@github.com:wangwangscodeheart/oneDNN-CPU-Performance-Engineering.git` (local-only commits; not pushed; no Release tag)
- Local commits:
  - M2 formal source (Candidate A base): `b0a357a25dddba1986ab241477d6f8293cd1a7f3`
  - M2 final record: `ee3452cff9afcde50936f6df38d453f217163e57`
  - M3 checkpoint/report: `d46dc23910230db3a23790511e9061585bf3c0d8`, `1d943b33b6759a080aceaad895f5f2f0aaf9eaf0`, final record `f44af7faf66f8228c545ed656eb9e44a5895ae83`
  - M4 Candidate B core source: `f5bbea8b63fac3cc7512b785fde489a1b649a205`
  - M4 tools/scripts/dataset/evidence checkpoint: `b1c2ac4c1384771666c1c75cba36280615592667`
  - M4 report/state/evidence commit: `e223cd703e111aaa79dcaa4540f6b3012f066d32`
  - Final M4 SHA-record follow-up commit: HEAD after this update on `project05/main`.
- `.idea/` remains untracked pre-existing metadata; build directories ignored by upstream `.gitignore`. No build artifacts/temp diagnostic code committed.
- Build directories and source mapping:
  - U: `D:\_w05_m4_u` @ `4db28466` → `build/m4-u-release` (dnnl SHA `B2A39E81...`, benchdnn `4051040B...`)
  - A: `D:\_w05_m4_a` @ `b0a357a2` → `build/m4-a-release` (dnnl `A00B9B8A...`, benchdnn `CCDD83C8...`)
  - B: working tree at `f5bbea8b6` → `build/m4-b-release` (dnnl `98AA48CB...`, benchdnn `60F2BAF4...`)
  - Regression builds `build/win-release`, `build/win-debug`, `build/win-asan` rebuilt from B source; DLLs refreshed in test directories.
  - Probes: `build/tools/m4-probe-{u,a,b}`, `build/tools/m4life-{u,a,b}`, `build/tools/m1life-{u,a,b}`; new tools `tools/project05/m4_probe`, `tools/project05/platform_probe`.
- Full SHA256 list: `docs/project05/evidence/m4/build/binary_sha256_all.txt`. Note oneDNN verbose version strings reflect configure-time HEAD (`f44af7fa` for m4-b-release, `4db28466` for incremental win-* builds); binary hashes, diagnostics and source commits are authoritative.

## Confirmed environment

- CPU: Intel Core i7-14650HX (family 6 model 183 stepping 1): 8 P-cores with SMT (logical 0–15) + 8 E-cores (logical 16–23), 24 logical CPUs, 1 NUMA node; effective ISA `avx2_vnni`; no AVX-512/AMX.
- Caches: 64 B line; P L1d 48 KB 12-way, L1i 32 KB 8-way, L2 2 MB/core; E L1d 32 KB 8-way, L1i 64 KB 8-way, L2 4 MB shared per 4 E-cores; L3 30 MB 12-way shared.
- Platform probe on host: `get_per_core_cache_size(1/2/3)=32768/1048576/1310720`, `get_num_cores()=12`; `std::thread::hardware_concurrency()=24` regardless of process affinity mask; L3 estimate `1310720*24=31,457,280` B.
- Memory/OS: 16 GB DDR5-5600 (15.71 GiB visible), Windows 11 Home 10.0.26300, Lenovo Legion Y7000P IRX9 (83DG).
- Toolchain: VS2022 17.14.37 MSVC 19.44.35228 + Windows SDK 10.0.26100.0; CMake 4.4.2; Ninja 1.13.2; Git 2.55.0. No GCC/Clang/perf/objdump/readelf; WSL2 kernel installed with no distro; non-admin; no usable Python. MSVC ASan runtime available.
- oneDNN runtime: CPU-only, OpenMP (MSVC vcomp 2.0), shared library; `ONEDNN_ENABLE_CONCURRENT_EXEC=OFF` default.

## Completed M0–M3 (preserved)

- M0: takeover/environment/fixed baseline/builds/tests/dispatch trace; report `PROJECT05_M0_REPORT.md`.
- M1: mechanism research/prototypes/overlap check; report `PROJECT05_M1_DESIGN.md`.
- M2: formal +62/-0 core policy (`should_enable_avx2_f32_plain_b_copy`, zero-offset guard, post-heuristic flip, opt-in diagnostic), paired perf, correctness/guard/ASan sample; report `PROJECT05_M2_IMPLEMENTATION.md`; evidence `evidence/m2/README.md`.
- M3: correctness hardening/memory safety/concurrency/ASan/G1–G4 adverse perf; report `PROJECT05_M3_HARDENING.md`; evidence `evidence/m3/README.md`. M3 source == M2 `b0a357a2`.

## Completed M4 tasks (2026-12-17)

1. **Phase A**: verified HEAD/workspace/remotes; independent worktrees/builds U/A/B with same compiler/Release/OMP/ISA; recorded binary SHA256; built matching probes (`m2_probe`, `m1_probe`, new `m4_probe`, `platform_probe`).
2. **Phase B**: froze Discovery (72 shapes), Holdout (15 domain + 6 controls + 4 strided), Final Regression (93 lines, 92 2D shapes) before Candidate B design; manifest `evidence/m4/datasets/FREEZE_MANIFEST.md` (2026-12-17T11:59:17Z). Holdout was not used for threshold selection.
3. **Phase C**: read all M3 G4 raw model records; fresh 7-pair U vs A reproduced G1 ALL24 0.953x/P8 1.097x, G4 2x2048x2304 0.827x P8/0.536x ALL24, 6x3072x2368 0.878x ALL24, 20x2056x2368 0.950x ALL24, 20x2056x2304 1.141x ALL24; config/copy model verified (`model_m4_config.csv`).
4. **Phase D**: computed FLOPs, logical/spanned weight bytes, copy calls/bytes (`M_chunks*N_chunks*K*wei_n_blk*4`), repeated M_chunk copies, q=FLOPs/copied-byte, cache estimate; identified cache-resident small-M/high-thread region as adverse and W>L3 as copy-favorable; no PMU claims.
5. **Phase E**: thread/affinity isolation 1t/T2/T4/P8/P16/E8/MIX16/ALL24/default on G1, 2x2048x2304, 32x4096x4104, 256x4096x4104 (U vs A and U vs B); confirmed core/thread-count/SMT/M_chunks effects without hardcoding CPU type.
6. **Phase F**: cold/flush/rotation/weight-change probes, primitive creation/cache lifecycle (cold ~0.38–0.47 ms, cached 0.005–0.008 ms, first exec overhead), prepacked reference with reorder cost counted separately (B plain remains 1.12–1.40x slower exec than prepacked; reorder 0.96–8.08 ms).
7. **Phase G/H/I**: defined and compared 3 mechanism-based variants on Discovery only (V1 q>=8; V2 q>=8/16 with oversubscription; V3 q>=12); selected V2 as Candidate B before Holdout; V2 removed all Discovery sub-0.95 rows (worst 1.0 vs A worst 0.478) while keeping all target shapes.
8. **Phase J**: implemented B source in `brgemm_matmul_utils.cpp` (domain split, cost struct, span/L3/q/nthr gate, opt-in fallback diagnostic); verified initialization order/overflow/zero/unknown-platform fallback. Reran all M3 regression assets on B (updated expected-hit model and guard/concurrency shapes to exercise enabled+fallback paths, no weakened checks): correctness PASS (59 probes, 24 modes max tol 0.00769, 38 benchdnn parity, 35 config rows), memory 82/82 PASS, concurrency 7/7 PASS, ASan PASS (instrumented build + negative control + probe + benchdnn), M2 216/216 PASS, upstream tests 47/117 passed Release+Debug, api-c/ctest/smoke/shapes_2d/bitwise PASS.
9. **Phase K**: frozen-strategy final audit: 5-pair 92-shape matrix P8/ALL24 for A and B, 7-pair negative/boundary set, 9-pair fallback/U-U noise checks, strided holdout, targeted single-shape rechecks; all raw logs/CSVs retained. Target 12/12 positive (P8 median 1.572x, worst 1.123x; ALL24 1.479x, worst 1.137x); ENABLE rows 52/52 ≥1.058x P8 and 47/47 ≥1.094x ALL24; Holdout P8 median 1.327x/ALL24 1.130x, 0/15 ≤0.95; non-target medians ~1.000.
10. **Phase L–M**: documented mechanism evidence vs hypotheses; documented single-host/no-PMU limits; added unexecuted cross-platform POSIX template `scripts/project05/run_m4_cross_platform_template.sh`.
11. **Deliverables**: `docs/project05/PROJECT05_M4_PERFORMANCE_AUDIT.md` (A–V), `docs/project05/evidence/m4/README.md`, updated `PERFORMANCE.md` section 14 and this state file; all evidence committed locally.

## Key confirmed findings (M4)

- Final policy: `span_bytes <= l3_est` and `q < 8` (or `<16` when `nthr > get_num_cores()`) → fallback to upstream direct path. At ALL24, `20x2056x2368` (q=10<16) and `16x2056x2312` (q=7.81<16) fall back; at P8, q=10 shapes are kept while q=7.81/1/3 fall back.
- Severe A regressions are removed: 2x2048x2304 0.524x ALL24 / 0.821x P8 → B ~1.0; G1 16x2056x2312 E8 0.849→0.969, MIX16 0.839→1.024, ALL24 0.953→1.019; G4 6x3072x2368 ALL24 0.878→1.002; 20x2056x2368 ALL24 0.950→~0.97–1.04 (noise).
- Trade-offs accepted (not hidden): A wins sacrificed on 6x3072x2368 P8 1.173x, 16x2056x2312 P8 1.097x/P16 1.492x/T2 1.182x, 20x2056x2304 ALL24 1.141x, holdout 12x2304x2560 P8 1.621x, 96x2304x2528 ALL24 1.148x. These are intentionally un-tuned after Holdout freeze.
- Measurement noise: fallback path is config/path-identical to U; 9-pair U-U noise floor 0.972–1.026 medians; 5-pair batch outliers (e.g., 48x P8 0.948, non-target 32x4096x1000 0.917) rechecked single-shape 9-pair at 0.997/0.999.
- Lifecycle: cached create 0.005–0.008 ms; cold create 0.38–0.47 ms; first exec overhead dominates tiny one-shot shapes; copy scratchpad `nthr*262,784+256` B (6.3 MB ALL24).
- Prepacked remains faster in execution (1.12–1.40x) but requires reorder (0.96–8.08 ms); plain policy gain is not compared as removing packing cost.

## Known issues / limitations / risks

- Single hardware (i7-14650HX); no Linux/GCC/Clang/UBSan/TSan/TBB; no PMU/perf counters; no cross-hardware AVX2 performance claim. WSL same-CPU is not independent hardware.
- L3 estimate is a portable proxy (`per_core_L3 * hardware_concurrency`); `get_num_cores()=12` on this hybrid is an imperfect physical-core proxy used only for the 8→16 threshold. Unknown cache/topology keeps prior M2 behavior (documented fallback risk).
- Thresholds q>=8/16 are empirical, connected to copy bytes/L3/oversubscription; some small-M wins in cache-resident region are sacrificed; holdout shows this trade-off.
- Sub-ms measurement noise/thermal/address-layout sensitivity: 5-pair medians can show ±5–12% on same-path shapes; single-shape 9-pair/U-U checks and raw ranges retained.
- Copy kernel JIT adds ~4–6 µs cached create; scratchpad up to 6.3 MB ALL24; cold creation ~0.4–0.5 ms.
- ASan covers C++ host code only (JIT uninstrumented; guard/canary covers edges); not a race detector.
- Non-zero submemory offsets remain upstream-unsupported/excluded by zero_offset guard; zero-point f32 rejected; packed sparse/AMX/dropout skipped upstream.
- One strided holdout ALL24 result (`96x2304:2304x2528` stride B=2560, fallback) had wide range 0.84–1.44 (5-pair median 1.197); treated as inconclusive noise, not retuned.
- Build-dir verbose version stamps reflect configure-time HEAD; binary SHA256 + diagnostics + commits are authoritative. `.idea/` untracked; nothing pushed; no Release tag.
- Upstream overlap monitoring: #6671/#6717/#6718 (AVX-512 plain f32 B traffic), #5894 (GEMV transA), #6177/#6316 (thread limit), open GEMV IR PRs; no upstream PR created.

## Completed M5 tasks (2026-12-17)

1. **Phase A**: verified diff scope baseline→HEAD (2604 files, 72467 insertions, 0 deletions; only `brgemm_matmul_utils.cpp` core source changed +166/-0).
2. **Phase B**: reviewed all modified functions (domain predicate, cost struct, cost evaluator, should_enable, init gating), includes, call chain, init ordering (flip after compute_blocking_heuristic, before LDB/set_B_flags/init_aux_values/init_scratchpad; only false->true).
3. **Phase C**: cost predicate reviewed (span<=l3_est, q>=8 or >=16 oversubscribed); documented limitations (get_num_cores=12 proxy, l3_bytes uses hardware_concurrency not affinity mask).
4. **Phase D**: platform cache API contract read (get_per_core_cache_size/get_num_cores); host values consistent with cost model.
5. **Phase E**: all autonomous tools/scripts/docs reviewed per SOURCE_AUDIT_LEDGER.json; cross-platform template unexecuted (out of scope).
6. **Phase F**: performance recomputed from raw CSVs — P8 median 1.1305x (52/52 ≥1.058x), ALL24 median 1.1165x (49/49 ≥1.094x); all regressions out-of-domain small shapes.
7. **Phase G**: negative-sample closeout re-verified; historical regressions brought to ~1.0 via generic cost condition.
8. **Phase H**: cross-platform review documented as not executed (no Linux/WSL distro).
9. **Phase I**: defect register — P0/P1/P2 none; P3 M5-01 (cache-unknown fallback) fixed and verified; open items documented as limitations.
10. **Phase J**: acceptance tests PASS — test_matmul 47/47, test_gemm_f32 117/117, benchdnn smoke 2/2; M5 fix verified by rebuild + all tests.
11. **Phase K**: deliverables written — SOURCE_AUDIT_LEDGER.json, REQUIREMENTS_TRACEABILITY.json (typo fixed), FINAL_ACCEPTANCE_SUMMARY.json, PROJECT05_M5_FINAL_AUDIT.md; PROJECT_STATE.md updated; evidence preserved (no history overwrite).
12. **Deliverables**: `docs/project05/PROJECT05_M5_FINAL_AUDIT.md`, `docs/project05/audit/FINAL_ACCEPTANCE_SUMMARY.json`, updated `PROJECT_STATE.md`; all committed locally pending M6.

## Next stage tasks (M6 — NOT yet authorized)

1. Push to origin and create Release tag (requires explicit M6 authorization).
2. Optional cross-platform verification if environment becomes available (Linux GCC/Clang/UBSan/TSan, POSIX template execution).
3. Repo tidy/seal before delivery.
4. No new optimization direction; no push/Release tag without explicit authorization.

## Unauthorized items (do not perform without explicit approval)

- Pushing to origin/upstream or creating a Release tag; force-pushing/rewriting history.
- Modifying upstream tests/assertions to lower requirements; loosening tolerances; hiding adverse samples; shape blacklists/product-name rules.
- New optimization features (second optimization, adaptive thread scheduling, blocking heuristic rewrite, BRGEMM/JIT microkernel rewrite, AVX-512/BF16/INT8/GPU work, API/ABI changes); large unrelated refactors; full oneDNN audit; BIOS/system global changes; hardware purchase; other project repos.
- Starting M5 or further performance tuning before formal M5 authorization; using diagnostic env/instrumentation in formal hot path beyond opt-in verbose.
