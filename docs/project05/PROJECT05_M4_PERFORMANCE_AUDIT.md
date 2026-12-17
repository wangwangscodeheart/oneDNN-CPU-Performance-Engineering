# PROJECT 05 — M4 Performance Audit & Policy Refinement

**AVX2 FP32 BRGEMM MatMul · Cost-Aware B-Buffer Policy · Performance Regression Control**

Date: 2026-12-17
Branch: `project05/main`
Host: Lenovo Legion Y7000P IRX9, Intel Core i7-14650HX (8 P-cores SMT2 + 8 E-cores, 24 logical CPUs, 30 MiB L3), Windows 11, MSVC 19.44 / OpenMP vcomp 2.0, effective ISA `avx2_vnni` (`brg_matmul:avx2` for FP32).
Status: **PASS — READY FOR M5 FINAL SOURCE AUDIT** (see section V).

All copy call/byte numbers in this report are software kernel counts from oneDNN configuration/diagnostics, not hardware DRAM/cache traffic. No PMU/perf counter data exists on this host and none is fabricated. Evidence index: `docs/project05/evidence/m4/README.md`.

---

## A. Repository and source versions

- Workspace: `D:\oneDNN-CPU-Performance-Engineering`.
- Upstream base: oneDNN `v3.14.2`, commit `4db284662a37cf46401655b5ee99391d9de52c00`.
- Branch: `project05/main`; complete upstream history preserved; `origin` remains local-only (nothing pushed, no Release tag).
- `upstream` remote unchanged: `https://github.com/uxlfoundation/oneDNN.git`.
- Local M4 commits (this stage):
  - Core source (Candidate B): `f5bbea8b63fac3cc7512b785fde489a1b649a205` — `cpu: x64: gate AVX2 f32 matmul B-copy policy by cache and compute cost`.
  - Audit tools/scripts/datasets: `b1c2ac4c1384771666c1c75cba36280615592667`.
  - Documentation/evidence commit: this report and state update (recorded in section T).
- M3 final record base commit: `f44af7faf66f8228c545ed656eb9e44a5895ae83`; M2 core commit `b0a357a25dddba1986ab241477d6f8293cd1a7f3`.
- M4 HEAD source diff vs fixed upstream: `src/cpu/x64/matmul/brgemm_matmul_utils.cpp` only, `166` insertions / `0` deletions total (M2 62 lines + M4 104 net new lines). M4 core commit itself changes 116 insertions / 12 deletions in that file.
- Worktrees used for independent sources:
  - U (`4db284662a37cf46401655b5ee99391d9de52c00`): `D:\_w05_m4_u`, build `build/m4-u-release`.
  - A (`b0a357a25dddba1986ab241477d6f8293cd1a7f3`): `D:\_w05_m4_a`, build `build/m4-a-release`.
  - B (working tree equal to `f5bbea8b6`): main workspace, build `build/m4-b-release`.
- Binary provenance (SHA256 in `docs/project05/evidence/m4/build/binary_sha256_all.txt`), key entries:
  - U `dnnl.dll` `B2A39E81...`, `benchdnn.exe` `4051040B...`.
  - A `dnnl.dll` `A00B9B8A...`, `benchdnn.exe` `CCDD83C8...`.
  - B `dnnl.dll` `98AA48CB...`, `benchdnn.exe` `60F2BAF4...`.
  - Rebuilt regression binaries: `build/win-release`, `build/win-debug`, `build/win-asan` from B source; DLLs refreshed in test directories before final regression reruns.
- Verbose version strings: m4-u-release reports `4db28466`, m4-a-release reports `b0a357a2`, m4-b-release reports `f44af7fa` (oneDNN stamps the configure-time HEAD; B source was not yet committed when configured). Candidate B behavior was verified through the `avx2_f32_plain_b_copy:*` diagnostics and source diff. The historical `build/win-*` configure-time stamps likewise still show `4db28466`; they were rebuilt from B source for regression.

## B. Three-version comparison and build environment

| Version | Source | Build dir | Role |
|---|---|---|---|
| Baseline U | clean oneDNN v3.14.2, `4db28466` | `build/m4-u-release` | reference |
| Candidate A | M2/M3 formal 62-line policy, `b0a357a2` | `build/m4-a-release` | prior accepted candidate |
| Candidate B | M4 refined policy, `f5bbea8b6` | `build/m4-b-release` | final candidate |

- Identical configuration for U/A/B: CMake VS 2022 x64, `CMAKE_BUILD_TYPE=Release`, `ONEDNN_BUILD_TESTS=ON`, `ONEDNN_BUILD_EXAMPLES=OFF`, `ONEDNN_GPU_RUNTIME=NONE`, `ONEDNN_CPU_RUNTIME=OMP`, `ONEDNN_LIBRARY_TYPE=SHARED`; MSVC 19.44.35228; OpenMP vcomp 2.0; ISA `avx2_vnni`; same benchdnn/`--mode=P`/`--max-ms-per-prb=100`/f32 `ab/ab/ab` inputs/timing.
- Host facts: 24 logical CPUs, 30 MiB L3, 2 MB P-core L2 / 4 MB shared E-core L2, 16 GB DDR5; no PMU, no `perf`, no WSL Linux distro; Windows timer has no cycles.
- `platform_probe` on host (`tools/project05/platform_probe`): `get_per_core_cache_size(1)=32768`, `(2)=1048576`, `(3)=1310720` (per logical CPU share), `get_num_cores()=12`, cache line 64; `std::thread::hardware_concurrency()=24` independent of process affinity mask.
- Probes built per version against matching build: `m2_probe` (reference/config/diagnostics), `m1_probe` (lifecycle/prepacked), new `m4_probe` (lifecycle/cold-warm), `platform_probe`.
- Measurement method: `benchdnn --matmul --mode=P --dt=f32 --stag=ab --wtag=ab --dtag=ab --max-ms-per-prb=100`; paired independent processes alternating base/candidate order (AB/BA) per pair; per-process min time (`%-time%`), paired speedup = cand/base per pair, median and range; 5 pairs for the full matrix (92 shapes), 7 pairs for historical negatives/boundaries, 9 pairs for fallback/noise checks. Benchmarks were run alone (no concurrent CPU-heavy work).

## C. Discovery / Holdout / Regression data sets

Frozen in `docs/project05/evidence/m4/datasets/FREEZE_MANIFEST.md` at `2026-12-17T11:59:17Z`, before Candidate B was designed or any Candidate B performance was measured.

- **B1 Discovery Set** (`scripts/project05/m4_shapes_discovery.txt`, 72 shapes): union of M1/M2/M3 shapes (`m2_shapes_target/validation/mchunks/nontarget`, `m3_shapes_g1/g2/g3_core/g3_kn/validation/controls`) minus holdout. Used for mechanism analysis, cost model and threshold design. 3-pair screening sweep (`summary_m4_disc3_*`) plus fresh 7-pair Phase C runs.
- **B2 Holdout Validation Set** (`scripts/project05/m4_shapes_holdout.txt` 15 domain shapes, `m4_shapes_holdout_nontarget.txt` 6 controls, `m4_shapes_holdout_strided.txt` 4 legal plain-stride cases): unseen M/N/K, weight working sets around and above L3 (18–65 MiB), M_chunks, tails (`200x2560:2560x2568`, `3x2048:2048x2320`, `96x2304:2304x2528`), and padded plain strides. Note: `48x3072:3072x3072` in `m4_shapes_holdout_nontarget.txt` is actually in-domain (N=3072 is not a power of two) and is reported as an in-domain holdout shape; file name was frozen as-is. Not used for threshold selection.
- **B3 Final Regression Set** (`scripts/project05/m4_shapes_regression.txt`, 93 lines, 92 benchdnn-parseable shapes; `m4_shapes_final_matrix.txt` excludes the batch-3D shape `8x128x128:8x128x128` which uses non-`ab` tags): union of target, M2/M3 validation, holdout, historical negatives, boundaries, non-target, regular MatMul/GEMV. Final audit executed after Candidate B source freeze.
- All shape-list SHA256 values are in the freeze manifest; raw logs and paired CSVs are retained.

## D. M3 G1–G4 adverse-sample reproduction

### D1. Raw M3 G4 records reviewed
M3 `model_perf_G4.csv` shows all G4 negatives were in-domain with `use_buffer_b=1`, `LDB=64`, `N_blk=64`, `K_blk=1024`, `wei_n_blk=64`, per-thread B buffer 262,144 B, copy calls `M_chunks*N_chunks*K_chunks`, copy bytes `M_chunks*N_chunks*K*wei_n_blk*4`, scratchpad `5,248 B` baseline vs `nthr*262,784+256 B` candidate (e.g., 2,102,528 B P8 / 6,307,072 B ALL24). All are small-M, cache-resident weight sets (18.6–29.1 MB <= 30 MB L3), sub-ms absolute time. G4 ALL24 negatives: `2x2048:2048x2304` 0.524x, `6x3072:3072x2368` 0.867x, `20x2056:2056x2368` 0.911x; P8 negative `2x2048:2048x2304` 0.821x. G1 `16x2056:2056x2312` ALL24 0.947x, E8 0.884x, P8 1.070x.

### D2. Fresh M4 7-pair reproduction (U vs A, fresh builds)
`summary_m4_phasec_{P8,ALL24}.txt`:

| shape | P8 A speedup (range) | ALL24 A speedup (range) | config / copy |
|---|---:|---:|---|
| 16x2056:2056x2312 | 1.097x (1.052–1.277) | 0.953x (0.887–1.067) | M_blk=16, M_chunks=1, 111 calls, 19.47 MB, LDB 64 |
| 2x2048:2048x2304 | 0.827x (0.633–0.905) | 0.536x (0.516–0.573) | M_blk=2, M_chunks=1, 72 calls, 18.87 MB |
| 6x3072:3072x2368 | 1.173x (1.102–1.291) | 0.878x (0.828–0.910) | M_blk=6, 111 calls, 29.10 MB |
| 20x2056:2056x2368 | 1.055x (0.999–1.143) | 0.950x (0.856–1.043) | M_blk=20, 111 calls, 19.47 MB |
| 20x2056:2056x2304 | 1.409x (1.314–1.536) | 1.141x (1.013–1.245) | same M/K but N=2304, 108 calls, 18.94 MB |
| 32x2048:2048x2304 | 1.481x (1.301–1.673) | 1.340x (1.251–1.476) | M_blk=32, 72 calls, 18.87 MB |
| 2x4096:4096x4104 | 1.159x (1.109–1.351) | 1.067x (1.038–1.099) | W=67 MB > L3 |
| 8x4096:4096x4104 | 1.502x (1.157–1.579) | 1.227x (1.167–1.522) | G2 small-M |
| 16x4096:4096x4104 | 1.584x (1.223–1.763) | 1.414x (1.352–1.680) | G2 |
| 32x4096:4096x4104 | 1.693x (1.237–1.783) | 1.487x (1.443–1.602) | G2 |
| 256x4096:4096x4104 | 1.116x (1.081–1.142) | 1.644x (1.624–1.719) | M_chunks=8/7, 545/477 MB copies |
| 255x2056:2056x2368 | 1.175x (1.084–1.289) | 1.255x (1.154–1.455) | M_chunks=8/2, W=19.5 MB |
| 224x3072:3072x4104 | 1.202x (1.165–1.292) | 1.411x (1.385–1.443) | W=48 MB |

The M3 G1/G4 pattern is reproduced with identical blocking/copy volume; `20x2056x2304` vs `20x2056x2368` shows that baseline direct-path speed depends strongly on N/stride (base P8 0.4497 vs 0.3343 ms) while the copy path is similar (0.3177 vs 0.3155 ms), so the gain depends on both copy amortization and direct-path stride behavior.

### D3. Thread isolation (Phase E, U vs A, 5 pairs; G1 P8/ALL24 7 pairs)
`summary_m4_phasee_*`, `summary_m4_phasec_*`; full A/B comparison in section G.

## E. B-buffer cost analysis

- Work estimate: `FLOPs ≈ 2*M*N*K` (double, overflow-safe for comparisons; not hardware instruction count).
- Logical weight bytes `W = K*N*4`; actual plain span `span = (K-1)*B_row_stride + N*4` (B_strides in bytes; for contiguous `ab` equals `K*N*4`; padded plain strides increase span).
- Software copy traffic per execution: `copy_bytes = M_chunks * N_chunks * K * wei_n_blk * 4`, `copy_calls = M_chunks * N_chunks * K_chunks` (verified against M3 diagnostic counters; `K_chunks` includes K tail, copy copies only actual K rows per panel; N padding uses `N_chunks*wei_n_blk >= N`). It is not simply `M_chunks*W` unless N is 64-aligned and `wei_n_blk` matches N; e.g. `N=2312` copies 37*64=2368 columns per row.
- Actual reuse: one copy per `(M_chunk, N_chunk, K_chunk)` per execution; if `M_chunks > 1` the whole B is re-copied per M chunk (`256x4096x4104` P8: 8 chunks, 2080 calls, 545.26 MB copied; ALL24: 7 chunks, 1820 calls, 477.10 MB). Copy work is distributed over OpenMP threads as copy tasks; each thread owns a 256 KiB B buffer (`262,784 B` scratchpad + 256 B overhead per thread).
- Arithmetic intensity relative to copy traffic: `q = FLOPs / copy_bytes ≈ M/(2*M_chunks) * N/N_padded`. For `M=2, M_chunks=1`: q≈1 FLOP/copied byte; `M=32, M_chunks=1`: q≈16; `M=256, M_chunks=8`: q≈16; `M=255, M_chunks=2`: q≈64. `M_chunks` changes with blocking/nthr (e.g., 256x4096x4104 M_blk 256/128/64/32 for 1t/2t/4t/8t, 37 for 24t).
- Total scratchpad B cost: `nthr*262,784 + 256` bytes (e.g., 1t 263,040; P8 2,102,528; ALL24 6,307,072); base scratchpad without policy 5,248 B (P8 small shapes) / 15,488 B (ALL24).
- Copy cost model vs observed behavior: when W fits L3 and compute work per copied byte is low, extra copy read+write traffic (plus extra BRGEMM read of compact buffer) dominates or exceeds the direct-path penalty; when W exceeds L3, the direct path pays DRAM/strided-access penalties across all M chunks and copy wins even at q≈1 (`2x4096:4096x4104` 1.159x P8 / 1.067x ALL24). These are software/config/measured-time relations, not DRAM-counter evidence.

## F. Cache working set and data movement

- Observed via source/platform probe: L3 = 30 MiB, per-core L3 share API returns 1,310,720 B (30 MiB / 24 logical CPUs). Total L3 estimate used by Candidate B: `l3_bytes = get_per_core_cache_size(3) * std::thread::hardware_concurrency()` = 31,457,280 B on this host (exact 30 MiB). `hardware_concurrency()` remained 24 under P8/E8/ALL24 affinity masks.
- Direct path reads plain B with `LDB = N` (e.g., 2304/2368/4104 floats = 9,216/9,472/16,416 B row stride); compact path reads `LDB = wei_n_blk = 64` (256 B row stride) from per-thread 256 KiB buffer. `q` and span are known; L1/L2/L3 miss counts, TLB misses, IPC and DRAM bandwidth are **not observable** on this host and are not claimed.
- Multi-thread working set: compact B per thread fits in its 256 KiB buffer; total compact scratch footprint at ALL24 is 6.3 MB (plus original plain B still in memory/L3). Direct working set per execution is `M_chunks * W` rows touched with large strides; all threads share the same B.
- Cold/hot/streaming probe (`m4_probe`, single process, qualitative; 64 MiB write pass approximates but does not prove complete cache clearing; rotation uses 2–4 distinct B buffers so footprint exceeds L3):

| shape / config | variant | warm min ms | cold min ms | rotate min ms | weight-change min ms |
|---|---|---:|---:|---:|---:|
| 16x2056:2056x2312 P8 | U | 0.254 | 0.473 | 0.648 | 0.296 |
| 16x2056:2056x2312 P8 | A | 0.249 | 0.365 | 0.456 | 0.258 |
| 16x2056:2056x2312 P8 | B | 0.251 | 0.362 | 0.652 | 0.287 |
| 2x2048:2048x2304 P8 | U | 0.090 | 0.255 | 0.428 | 0.122 |
| 2x2048:2048x2304 P8 | A | 0.195 | 0.289 | 0.409 | 0.126 |
| 2x2048:2048x2304 P8 | B | 0.082 | 0.323 | 0.433 | 0.112 |
| 20x2056:2056x2304 P8 | U | 0.767 | 0.522 | 0.770 | 0.391 |
| 20x2056:2056x2304 P8 | A | 0.381 | 0.389 | 0.497 | 0.335 |
| 20x2056:2056x2304 P8 | B | 0.290 | 0.422 | 0.518 | 0.336 |
| 32x4096:4096x4104 P8 | U | 3.943 | 4.150 | 4.795 | 5.044 |
| 32x4096:4096x4104 P8 | A | 2.475 | 2.516 | 2.598 | 2.547 |
| 32x4096:4096x4104 P8 | B | 2.488 | 2.718 | 2.811 | 2.716 |
| 256x4096:4096x4104 P8 | U | 13.702 | 13.600 | 14.378 | 14.077 |
| 256x4096:4096x4104 P8 | B | 12.185 | 13.329 | 16.525 | 13.497 |

Interpretation (single-process probe has high variance; benchdnn paired data in sections H/N is authoritative): for cache-resident small-M shapes, the copy path's advantage is largest in warm steady-state and shrinks or reverses under cold/streaming/affinity-stressed runs depending on shape (e.g., 16x E8 warm B 0.765 vs U 0.805, cold/rotate mixed; 2x A dramatically slower warm than U); for W > L3 (32x/256x), copy stays faster in warm, cold, rotated and weight-change states. The caching state explains why repeated same-weight steady-state is the most adverse regime for small-W copy policy.

## G. Thread and hybrid architecture isolation experiments

`summary_m4_phasee_*` (U vs A, 5 pairs; P8/ALL24 from 7-pair Phase C) and `summary_m4_final_B_*` (U vs B, 5 pairs). Paired median speedups (x):

| config | 16x2056x2312 A / B | 2x2048x2304 A / B | 32x4096x4104 A / B | 256x4096x4104 A / B |
|---|---:|---:|---:|---:|
| 1t | 0.994 / 1.050 | 0.838 / 0.993 | 1.125 / 1.150 | 1.194 / 1.193 |
| T2 | 1.182 / 0.996 | 0.993 / 0.973 | 1.272 / 1.193 | 1.240 / 1.222 |
| T4 | 1.016 / 0.994 | 0.765 / 1.024 | 1.076 / 1.235 | 1.089 / 1.119 |
| P8 | 1.097 / 0.996 | 0.827 / 1.006 | 1.693 / 1.713 | 1.116 / 1.138 |
| P16 | 1.492 / 0.968 | 0.953 / 1.011 | 1.668 / 1.697 | 1.765 / 1.770 |
| E8 | 0.849 / 0.969 | 0.478 / 0.993 | 1.076 / 1.048 | 1.181 / 1.188 |
| MIX16 | 0.839 / 1.024 | 0.381 / 0.896 | 1.024 / 1.173 | 1.239 / 1.209 |
| ALL24 | 0.953 / 1.026 | 0.536 / 0.959 | 1.487 / 1.410 | 1.644 / 1.581 |
| DEFAULT | 0.950 / 1.034 | 0.501 / 1.001 | 1.487 / 1.490 | 1.604 / 1.576 |

(Values for B in the P8/ALL24 columns are from the 5-pair final matrix; B 7-pair Phase C values are 16x 1.002/1.019, 2x 0.969/1.054, 32x 1.696/1.476, 256x 1.105/1.699; the differences between 5- and 7-pair runs on the small fallback shapes are sub-ms noise, see I/Q.)

Observations:
- Core architecture vs thread count: P8 (8 physical P threads) and E8 (8 E threads) use the same thread count but differ; E8 baseline and candidate are both slower in absolute time (2x2048x2304 P8 base 0.0915 vs E8 0.189 ms). The A policy is a stable loss on E8/MIX16 for small cache-resident shapes (0.849/0.839), while P16 (P8+SMT) shows a large apparent A win (1.492) because baseline direct path slows on SMT; Candidate B falls back on these small-W shapes, removing E8/MIX16/ALL24/default losses and also giving up P16/T2/P8 wins on the same shape. This is a deliberate conservative trade-off; core type itself is not hardcoded.
- 2x2048x2304: A loses severely at every high-thread/heterogeneous config (0.381–0.827); B falls back and removes the severe regression (9-pair single-shape P8 0.969, ALL24 0.995; MIX16 0.896 is a noisy 65 µs fallback deviation, same-path).
- Positive large-W shapes: `32x4096x4104` (W=67 MB) and `256x4096x4104` are positive on every config for A and B (E8 lowest ~1.05–1.19, P16/ALL24 highest 1.6–1.77); Candidate B keeps them. No adaptive threading is implemented.
- M_chunks: `256x4096x4104` copies per M chunk (1t M_chunks=1 → 8, etc.) and still wins across 1t–ALL24; multi-chunk repeated copies are not a universal loss. `255x2056x2368` (M_chunks=8 P8 / 2 ALL24) wins 1.163x/1.233x; `224x3072x4104` wins 1.214x/1.375x (final matrix).

## H. Cold/hot cache, weight reuse, primitive creation, prepacked reference

- **F1 Cold/streaming**: 64 MiB flush and multi-buffer rotation; see F table. No claim of exact cache clearing; rotation changes memory footprint and contents. Copy path wins for W>L3 in all cache states, and its advantage for cache-resident small-M shapes is warm-state dependent.
- **F2 Steady-state reuse**: benchdnn `--mode=P` does one unmeasured warm-up then time loop; lifecycle probe reports first exec / warm-up / steady min/avg. For `2x2048x2304` B lifecycle median: cold create 0.381 ms, cached create 0.0052 ms, first exec 0.867 ms, warm-up 0.141 ms, steady min 0.049 ms; for `32x4096x4104`: cold create 0.454 ms, cached 0.0066 ms, first exec 3.330 ms, warm-up 2.281 ms, steady min 2.285 ms; for `256x4096x4104`: 0.451 / 0.0082 / 11.455 / 13.157 / 13.285 ms. First execution includes runtime/JIT/OpenMP start-up and is much larger than steady state on small shapes; the policy does not alter this contract.
- **F3 Weight change**: probe changes B contents between timed executes (and rotates distinct weight buffers). Candidate B performance follows warm/cold behavior as above; numerical correctness under weight change/repeat-change is re-verified by the B FP64 reference probes (section M; max tolerance ratio 0.00769, repeats bitwise identical).
- **F4 Primitive creation/cache**: probe disables the primitive cache (capacity 0) for cold creation, restores capacity 1024 and warms the cache for cached creation. B cold create (pd+prim, JIT) 0.381–0.470 ms; cached create 0.005–0.008 ms; cold vs cached ratio ~50–90x. `benchdnn` per-shape `min_ctime` is ~0.010–0.018 ms (cache hit during timed loop) and max ctime ~0.7–8 ms (first cold creation) in raw logs. Copy-policy hits add copy-kernel JIT on cold creation (M2/M3 ~+4–6 µs cached-create delta; M4 final matrix cached ctime still ~0.011–0.022 ms vs base ~0.008–0.016 ms). Single execution after creation vs R=1/10/100 reuse totals are in the lifecycle/prepacked logs; one-shot small shapes pay ~0.4–1 ms creation before any policy benefit.
- **F5 Prepacked reference** (m1_probe, P8, 5 alternating reps, median min ms; `phaseF_prepacked_BU.log`):

| shape | plain U | plain B | prepacked exec B (reorder excluded) | B plain/prepacked exec | reorder exec | reorder create cold | plain cold create B |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16x2056:2056x2312 | 0.2476 | 0.2475 | 0.1773 | 1.40x | 0.959 | 0.164 | 0.885 |
| 20x2056:2056x2304 | 0.3604 | 0.2749 | 0.2085 | 1.32x | 1.054 | 0.159 | 0.880 |
| 32x4096:4096x4104 | 4.3062 | 2.7031 | 2.0568 | 1.31x | 8.075 | 0.178 | 0.883 |
| 32x4096:4096x3072 | 3.9787 | 1.4510 | 1.2475 | 1.16x | 4.515 | 0.185 | 0.798 |
| 256x4096:4096x4104 | 14.8492 | 13.3439 | 11.9292 | 1.12x | 8.084 | 0.194 | 0.905 |

Prepacked execution is still faster than plain B-copy (1.12–1.40x) but requires a one-time reorder (0.96–8.08 ms for these shapes) and a different weight-preparation contract; it is reported as mechanism reference only, never as a like-for-like plain-input gain. For cache-resident fallback shapes `16x2056x2312`, B plain equals U plain (0.2475 vs 0.2476), confirming identical fallback execution in the probe.

## I. Candidate strategy comparison (Discovery only)

Three mechanism-based variants were compared using the Discovery screening data (96 measured in-domain hit rows across P8/ALL24/1t/T4/E8 and M2/M3 sets); `variant_eval_console.txt`:

Definition (all keep the M2 domain predicate unchanged; only add a cost gate when `span_bytes <= l3_estimate`; `l3_estimate = per_core_L3 * hardware_concurrency = 31,457,280 B`):
- **V1**: enable only if `q = FLOPs / copy_bytes >= 8`.
- **V2 (selected)**: enable if `q >= 8`, doubled to `q >= 16` when `nthr > get_num_cores()` (oversubscribed relative to physical cores; `get_num_cores()=12` on host so 1t/T2/T4/P8/E8 use 8, P16/MIX16/ALL24/default use 16).
- **V3**: enable only if `q >= 12`.

| subset | A (no gate) | V1 | V2 | V3 |
|---|---:|---:|---:|---:|
| ALL measured hits (n=96): median / geo / worst / <=0.95 | 1.395 / 1.481 / 0.478 / 8 | 1.395 / 1.513 / 0.950 / 1 | 1.395 / 1.512 / 1.000 / 0 | 1.390 / 1.506 / 1.000 / 0 |
| P8 only (n=42): worst / <=0.95 / >=1.05 | 0.827 / 1 / 41 | 1.000 / 0 / 39 | 1.000 / 0 / 39 | 1.000 / 0 / 37 |
| ALL24 only (n=42): worst / <=0.95 / >=1.05 | 0.536 / 3 / 38 | 0.950 / 1 / 38 | 1.000 / 0 / 37 | 1.000 / 0 / 37 |
| M2 target (n=30): worst / <=0.95 | 1.067 / 0 | 1.067 / 0 | 1.067 / 0 | 1.067 / 0 |
| M2 validation (n=21): worst / <=0.95 | 0.849 / 1 | 1.000 / 0 | 1.000 / 0 | 1.000 / 0 |

V2 and V3 both eliminate all Discovery sub-0.95 cases; V2 keeps more P8/validation wins than V3 (V2 had 82/96 rows ≥1.05x vs V3 80/96; V2 differs from V3 on P8/1t/T2/T4 cache-resident low-q shapes such as `20x2056x2304` P8 1.409x and `20x2056x2368` P8 1.055x, which V2 keeps). V1 leaves the ALL24 `20x2056x2368` 0.950x case; V2 fixes it via the oversubscription threshold. V2 was frozen as Candidate B before any Holdout performance measurement.

Known Discovery losses under V2 (documented, not hidden): `6x3072x2368` P8 A 1.173x lost (fallback ~1.0); `16x2056x2312` P8/P16 A 1.097x/1.492x and T2 1.182x lost (fallback ~1.0; candidate B still fixes E8 0.849/MIX16 0.839/ALL24 0.953/default 0.950); `20x2056x2304` ALL24 A 1.141x lost (P8 1.409x kept); `20x2056x2368` P8 A 1.055x kept, ALL24 0.950x removed.

## J. Final strategy selection and rationale

Candidate B (V2) is selected as the single primary policy:
- **Mechanism**: B-copy adds `M_chunks*N_chunks*K*wei_n_blk*4` software bytes and per-thread scratchpad; its payoff over direct plain B depends on whether B is cache-resident (`span_bytes <= L3 estimate`) and whether compute per copied byte (`q`) amortizes it. When B exceeds the last-level cache, copy stays beneficial even at q≈1 (observed for 2x/5x/7x/10x/12x/14x shapes with W > 30 MiB). When B fits L3 and q is low, steady-state direct reads are cheap and the extra copy traffic/parallel work can dominate; at higher-than-physical-core thread counts the copy path also suffers more synchronization/imbalance, so the required amortization is doubled.
- **No overfitting**: no shape blacklists, no i7-14650HX name checks, no benchmark-identity checks, no per-shape thresholds; only capacity/FLOPs/thread-topology quantities available in config/platform code. Thresholds 8/16 FLOPs per copied byte are empirical but connected to copy-byte count, L3 capacity and core oversubscription; unknown hardware risks are documented (section S).
- **Verified on fresh Holdout**: see section O; overall positive, no confirmed enabled-domain regression, with some small-M wins deliberately sacrificed (listed in Q).

## K. Actual source modification and statistics

- Commit: `f5bbea8b63fac3cc7512b785fde489a1b649a205`, file `src/cpu/x64/matmul/brgemm_matmul_utils.cpp` only; M4 commit stat +116/−12; total M4+prior source vs upstream +166/−0.
- Changes:
  1. Split existing predicate into `is_avx2_f32_plain_b_copy_domain(...)` (same M2 conditions) and `should_enable_avx2_f32_plain_b_copy(...)`; added `avx2_f32_plain_b_copy_cost_t` and `evaluate_avx2_f32_plain_b_copy_cost(...)`.
  2. Cost gate uses locally computed chunk counts from pre-aux fields (`div_up(M, M_blk*M_chunk_size)` etc.; `init_aux_values` runs later), `wei_n_blk` with the later alignment adjustment replicated, `span_bytes` from `B_strides[1]`, `l3_bytes = get_per_core_cache_size(3) * std::thread::hardware_concurrency()`, `get_num_cores()` oversubscription check, double-precision FLOPs/copy bytes.
  3. `should_enable...` now returns domain && cost-profitable; the hook still flips `use_buffer_b` only before LDB/scratchpad derivation (same timing as M2: after `compute_blocking_heuristic`, before `get_actual_LDB`/aux values). No blocking heuristic, BRGEMM kernel, copy kernel, scratchpad formula, public API/ABI, or other optimization changed.
  4. Opt-in verbose diagnostic on domain-matched but cost-declined decisions: `avx2_f32_plain_b_copy:fallback,reason=cache_resident_low_compute,...` with M/N/K, chunks, q, threshold, l3_bytes, span_bytes, nthr, cores; only emitted under `ONEDNN_VERBOSE=dispatch`, no effect when disabled. Existing `:enabled` line unchanged.
- Edge/validity checks: chunk elems <=0 or wei_n_blk <=0 or copy_bytes <=0 returns default (prior behavior); zero/unknown cache (`per_core_l3==0 || hardware_concurrency()==0`) keeps M2 behavior (no gate); unknown core count uses low threshold; `B_strides[1]<=0` falls back to `N*b_dt_sz`; arithmetic uses `double` for products; `data_type_vnni_granularity(f32)=1` verified in source; domain fixes M<=256/f32/AVX2.

## L. Final predicate and fallback contract

Domain (unchanged from M2): AVX2 effective ISA, f32 src/wei/dst/acc, static 2D, batch=1, plain src/wei/dst layouts, no bias/reduce/sum/eltwise/binary/scales/zero-point/decompression/sparse/compensation, not GEMV/runtime dims, not transposed/blocked B, `1 < M <= 256`, `N >= 2304`, `K >= 2048`, `N % 8 == 0`, N non-power-of-two, zero storage offsets (`offset0==0` all tensors), and `use_buffer_b` was false after upstream checks.

Candidate B adds: if cache/topology known and `span_bytes <= l3_bytes`:
- `min_q = 8` FLOPs per copied byte; `min_q = 16` if `nthr > get_num_cores()` (with `get_num_cores()>0`).
- enable copy iff `q = (2*M*N*K) / (M_chunks*N_chunks*K*wei_n_blk_eff*4) >= min_q`.

Fallback contract: when declined, `use_buffer_b` remains false, `LDB` remains plain `N*4` bytes, scratchpad remains baseline (`5,248`/`15,488` B on tested configs), blocking remains heuristic result, identical execution path to Baseline U (verified by config model, scratchpad equality, verbose fallback lines, and 9-pair fallback/noise checks; `model_m4B_config.csv`).

## M. Numerical, memory, concurrency and upstream regression (rerun on B)

All rerun after B source change (not reused from A):
- `run_m3_correctness.ps1` (adjusted expected-hit model to B; added enabled 32x and fallback 2x cases): **PASS** — 59 probe checks (41 PASS, 2 DOCUMENTED offset/baseline entries per M3 design, no failures), 24 numerical modes PASS with max tolerance ratio `0.00768894`, 38 benchdnn descriptor/attribute parity cases 38/38 ok (8 enabled, 30 expected fallback/other), 35/35 config matrix rows, PD thread sweep/M_chunks references PASS; no tolerance loosened.
- `run_m3_memory_safety.ps1` (guard shapes moved to enabled-path M=32 where needed; 3 fallback guard checks added): **PASS** — 82/82 rows PASS, `canary_ok=0` count 0, inputs unchanged 0 failures, pad_modified=0.
- `run_m3_concurrency.ps1` (enabled shape 32x2048x2304 plus fallback small-M scenario): **PASS** — 7/7 scenarios PASS, all worker/summary PASS, canary failures 0.
- M2 regression 36 cases × 6 configurations (1t/T2/T4/P8/ALL24/default; n_2312 expectation thread-aware): **216/216 PASS** (`regression_all_B.log`).
- `run_m3_asan.ps1` on rebuilt ASan B build: **PASS** — instrumentation/imports verified (utils 8513, matmul 40407, copy_utils 18125 __asan relocations), negative control detects heap-buffer-overflow rc=1, clean rc=0, 8 ASan probe cases (including B fallback + enabled) PASS no ASan report, 2 ASan benchdnn samples PASS. Scope caveat: JIT machine code is not ASan-instrumented (guard/canary covers edges); ASan is not a race detector.
- `run_m3_upstream.ps1` on B: **PASS** — `test_matmul` 47 passed/17 skipped Release+Debug; `test_gemm_f32` 117 passed/2 skipped Release+Debug; `api-c` Release+Debug rc0; ctest 2/2; benchdnn smoke candidate=base (250 tests:131 passed,113 skipped,6 mistrusted,0 failed, none involving policy); shapes_2d 10/10; bitwise 4/4; Debug benchdnn samples enabled/fallback all pass.
- Note: stale copies of `dnnl.dll` in test subdirectories were detected and refreshed from rebuilt B DLLs before final upstream/ASan verification; final runs used B behavior (fallback diagnostic verified in Debug sample). No upstream test/assertion was deleted or weakened.

## N. Complete target performance matrix (final frozen B, 5-pair U vs A/B)

Target set = `scripts/project05/m2_shapes_target.txt` (12 shapes). All target shapes retain ENABLE in B (W > L3 or q >= threshold). `A` and `B` columns are paired median speedups vs U; GFLOPS is B from benchdnn; Bcopy = B software copy bytes per execution; scratchpad B = `nthr*262,784+256` (2,102,528 P8; 6,307,072 ALL24).

P8:

| shape | base ms | A x | B x (range) | B GFLOPS | Bcopy MB | decision |
|---|---:|---:|---:|---:|---:|---|
| 2x4096:4096x4104 | 1.5231 | 1.301 | 1.328 (1.250–1.333) | 56.7 | 68.16 | ENABLE |
| 8x4096:4096x4104 | 2.2482 | 1.638 | 1.589 (1.520–1.631) | 187.4 | 68.16 | ENABLE |
| 32x4096:4096x4104 | 3.9546 | 1.396 | 1.713 (1.593–1.794) | 454.0 | 68.16 | ENABLE |
| 32x4096:4096x4112 | 3.8443 | 1.627 | 1.818 (1.643–1.884) | 496.9 | 68.16 | ENABLE |
| 32x4096:4096x4160 | 4.1681 | 1.957 | 1.988 (1.918–2.218) | 520.2 | 68.16 | ENABLE |
| 32x4096:4096x3072 | 4.0137 | 2.701 | 2.773 (2.680–2.937) | 557.2 | 50.33 | ENABLE |
| 32x4096:4096x6144 | 12.1844 | 3.345 | 3.599 (3.368–4.030) | 478.3 | 100.66 | ENABLE |
| 64x4096:4096x4104 | 5.7367 | 1.553 | 1.509 (1.468–1.577) | 568.7 | 68.16 | ENABLE |
| 128x4096:4096x4104 | 8.6419 | 1.387 | 1.350 (1.317–1.428) | 674.1 | 68.16 | ENABLE |
| 256x4096:4096x4104 | 15.7931 | 1.124 | 1.138 (1.097–1.149) | 619.9 | 545.26 | ENABLE |
| 32x2048:2048x4104 | 0.9032 | 1.149 | 1.123 (1.100–1.147) | 664.3 | 34.08 | ENABLE |
| 32x4096:4096x2304 | 1.5172 | 1.486 | 1.554 (1.402–1.571) | 604.5 | 37.75 | ENABLE |

ALL24:

| shape | base ms | A x | B x (range) | B GFLOPS | Bcopy MB | decision |
|---|---:|---:|---:|---:|---:|---|
| 2x4096:4096x4104 | 1.5999 | 1.037 | 1.137 (0.880–1.388) | 47.8 | 68.16 | ENABLE |
| 8x4096:4096x4104 | 1.8970 | 1.303 | 1.243 (1.176–1.426) | 174.8 | 68.16 | ENABLE |
| 32x4096:4096x4104 | 3.3070 | 1.472 | 1.410 (0.954–1.490) | 457.1 | 68.16 | ENABLE |
| 32x4096:4096x4112 | 3.6298 | 1.702 | 1.643 (1.356–1.670) | 478.3 | 68.16 | ENABLE |
| 32x4096:4096x4160 | 4.2163 | 1.893 | 1.849 (1.720–1.969) | 486.8 | 68.16 | ENABLE |
| 32x4096:4096x3072 | 2.9250 | 2.114 | 2.076 (1.977–2.100) | 564.3 | 50.33 | ENABLE |
| 32x4096:4096x6144 | 9.5100 | 2.425 | 2.955 (1.913–3.103) | 500.4 | 100.66 | ENABLE |
| 64x4096:4096x4104 | 5.1504 | 1.401 | 1.437 (1.410–1.522) | 599.8 | 68.16 | ENABLE |
| 128x4096:4096x4104 | 10.2810 | 1.524 | 1.520 (1.390–1.534) | 631.3 | 204.47 | ENABLE |
| 256x4096:4096x4104 | 25.5697 | 1.649 | 1.581 (1.507–1.680) | 532.2 | 477.10 | ENABLE |
| 32x2048:2048x4104 | 1.0448 | 1.305 | 1.227 (1.183–1.257) | 616.3 | 34.08 | ENABLE |
| 32x4096:4096x2304 | 1.5257 | 1.298 | 1.268 (1.041–1.419) | 510.5 | 37.75 | ENABLE |

Target aggregate (from `final_summary_console.txt`):
- P8: B median 1.572x, geomean 1.686x, best 3.599x, worst 1.123x, 12/12 ≥1.05, 0/12 ≤0.95; A median 1.520x, geomean 1.631x, worst 1.124x.
- ALL24: B median 1.479x, geomean 1.555x, best 2.955x, worst 1.137x, 12/12 ≥1.05, 0/12 ≤0.95; A median 1.498x, geomean 1.552x, worst 1.037x.
- Full 92-shape matrix: P8 B median 1.131x/geomean 1.349x; ALL24 B median 1.117x/geomean 1.274x. ENABLE rows: P8 52/52 ≥1.058x (median 1.496x, geomean 1.704x); ALL24 47/47 ≥1.094x (median 1.488x, geomean 1.602x). Raw per-pair CSVs and logs retained in `evidence/m4/perf/`.

## O. Independent validation results (frozen Holdout)

15 domain holdout shapes (`m4_shapes_holdout.txt`), P8/ALL24 5-pair U vs A/B; decisions from `model_m4B_config.csv`:

| shape | q | P8 B (range) | P8 A | ALL24 B (range) | ALL24 A | decision P8 / ALL24 |
|---|---:|---:|---:|---:|---:|---|
| 3x2048:2048x2320 | 1.47 | 0.982 (0.575–1.154) | 0.923 | 0.984 (0.911–1.065) | 0.804 | FALLBACK / FALLBACK |
| 12x2304:2304x2560 | 6 | 1.017 (0.991–1.070) | 1.621 | 1.033 (1.019–1.080) | 1.086 | FALLBACK / FALLBACK |
| 24x2048:2048x2368 | 12 | 1.058 (1.051–1.104) | 1.108 | 0.954 (0.891–1.031) | 0.955 | ENABLE / FALLBACK |
| 9x2560:2560x2432 | 4.5 | 1.035 (0.987–1.058) | 1.079 | 1.009 (0.900–1.184) | 0.890 | FALLBACK / FALLBACK |
| 3x4096:4096x4160 | 1.5 | 1.516 (1.220–1.673) | 1.483 | 1.094 (0.991–1.113) | 1.078 | ENABLE / ENABLE |
| 10x6144:6144x2560 | 5 | 2.180 (1.977–2.225) | 2.141 | 1.488 (1.424–1.586) | 1.555 | ENABLE / ENABLE |
| 14x3072:3072x4608 | 7 | 2.911 (2.390–3.026) | 2.900 | 2.024 (1.980–2.304) | 1.992 | ENABLE / ENABLE |
| 48x2048:2048x2368 | 24 | 1.104 (1.075–1.180) | 1.105 | 1.120 (1.033–1.153) | 0.959 | ENABLE / FALLBACK |
| 64x2048:2048x2560 | 32 | 2.496 (2.360–2.626) | 2.473 | 1.628 (1.522–1.865) | 1.742 | ENABLE / ENABLE |
| 96x2304:2304x2528 | 47.4 | 1.325 (1.247–1.412) | 1.330 | 1.003 (0.933–1.082) | 1.148 | ENABLE / FALLBACK |
| 200x2560:2560x2568 | 97.9 | 1.327 (1.129–1.374) | 1.310 | 1.223 (1.214–1.639) | 1.289 | ENABLE / ENABLE |
| 192x3072:3072x2368 | 32/48 | 1.236 (1.132–1.291) | 1.187 | 1.292 (1.267–1.309) | 1.214 | ENABLE / ENABLE |
| 250x2048:2048x2560 | 125/41.7 | 2.628 (2.533–2.816) | 2.544 | 1.719 (1.640–1.856) | 1.707 | ENABLE / ENABLE |
| 5x3072:3072x4104 | 2.47 | 1.387 (1.319–1.421) | 1.364 | 1.130 (1.103–1.139) | 1.132 | ENABLE / ENABLE |
| 18x2560:2560x3104 | 8.91 | 1.347 (1.255–1.358) | 1.346 | 1.218 (1.079–1.492) | 1.222 | ENABLE / ENABLE |

- Holdout aggregate B: P8 median 1.327x, geomean 1.466x, best 2.911x, worst 0.982x, 12/15 ≥1.05, 0/15 ≤0.95; ALL24 median 1.130x, geomean 1.229x, best 2.024x, worst 0.954x, 10/15 ≥1.05, 0/15 ≤0.95. (A: P8 median 1.346x, geomean 1.499x, worst 0.923x; ALL24 median 1.148x, geomean 1.211x, worst 0.804x.)
- Strided holdout (`m4_shapes_holdout_strided.txt`, 5 pairs; U vs A/B; 48x A-stride case rechecked 9-pair single-shape):
  - 24x2048:2048x2368 stride B=2400: P8 B 1.106x / A 1.125x; ALL24 B 1.053x / A 0.990x.
  - 64x2048:2048x2560 stride B=2568: P8 B 1.366x / A 1.358x; ALL24 B 1.339x / A 1.348x.
  - 96x2304:2304x2528 stride B=2560: P8 B 2.314x / A 2.289x; ALL24 B 1.197x / A 1.378x (fallback vs enabled; 5-pair noisy range 0.84–1.44; 9-pair single-shape not repeated — recorded as inconclusive).
  - 48x2048:2048x2368 stride A=2056: P8 B 0.948x 5-pair; targeted 9-pair single-shape B 0.997x (U-U self 1.003x), A 0.991x; ALL24 B 0.978x / A 1.000x. Confirmed noise, not regression.
- Honest holdout limitation: Candidate B sacrifices some small-M, L3-resident wins that A captured, most visibly `12x2304x2560` P8 (A 1.621x → B ~1.0 by q=6<8 fallback), `48x2048x2368` ALL24 (A 0.959x negative → B fallback neutral), `96x2304x2528` ALL24 (A 1.148x → B fallback 1.003x), and `9x2560x2432` P8 (1.079x → fallback 1.035x); these are not used to retune thresholds after seeing Holdout (Phase H/I4). Overall holdout remains positive and removes A's holdout negatives (3x P8 0.923, 9x ALL24 0.890, 48x ALL24 0.959).

## P. Non-target path performance regression

- Out-of-domain shapes in final matrix (34 shapes per config; pow2/transposed/small/tail/batch/GEMV/non-eligible layouts/attrs): B P8 median 1.000x, geomean 0.994x, range 0.900–1.046; ALL24 median 1.000x, geomean 1.003x, range 0.909–1.109. There is no code-path change for these rows (`model_m4B_config.csv` shows no hit, identical scratchpad/config); the few sub-0.95 rows are tiny/near-floor shapes (`33x65:65x17` 0.9 at ~2 µs, `127x129:129x63` 0.94 at ~5 µs, `32x4096:4096x2056` 0.949 with equal median times 1.2219 vs 1.2171 ms in paired 5-pair median). Targeted 9-pair single-shape recheck of `32x4096:4096x1000` (batch median 0.917): B 0.999x (base/cand medians 0.2763/0.2761 ms), U-U noise 0.996x; no regression.
- Non-target list `m2_shapes_nontarget.txt` (16 shapes): B P8 median 0.999x/geomean 0.994x; ALL24 median 0.999x/geomean 0.998x; no significant repeatable regression attributable to the policy.
- Domain fallback rows: `FALLBACK` aggregate B P8 median 1.001x (n=6, min 0.982), ALL24 median 1.009x (n=11, min 0.952, max 1.120), all path-identical to U; 9-pair ALL24 fallback check and U-U noise floor confirm ~1.0 (20x2056x2304 batch 0.945 border rechecked single-shape 0.989x; U-U self-comparison 0.941–1.041).

## Q. All adverse samples and disposition

| adverse sample / config | A result | B result | disposition |
|---|---:|---:|---|
| G1 `16x2056:2056x2312` ALL24 | 0.953x / 0.947x (M3) | 1.026x (5p), 1.019x (7p), 1.030x (9p) | **FALLBACK**, loss removed |
| G1 `16x2056x2312` E8 | 0.849x | 0.969x (5p fallback; 9p single-shape 0.971) | **FALLBACK**, loss removed |
| G1 `16x2056x2312` MIX16 | 0.839x | 1.024x | **FALLBACK**, loss removed |
| G1 `16x2056x2312` DEFAULT | 0.950x | 1.034x | **FALLBACK**, loss removed |
| G4 `2x2048:2048x2304` P8 / ALL24 | 0.827x / 0.536x | 1.006x / 0.995x (9p) | **FALLBACK**, severe loss removed |
| G4 `6x3072:3072x2368` ALL24 | 0.878x | 1.002x (9p) | **FALLBACK**, loss removed (P8 1.173x sacrificed) |
| G4 `20x2056:2056x2368` ALL24 | 0.950x | 0.971x (9p; 5p 1.037, 7p 0.937 noise) | **FALLBACK**, loss removed (P8 1.055x kept) |
| M2/M3 `20x2056:2056x2304` ALL24 | 1.141x (positive) | 0.952x (5p noise; 9p single 0.989x) | **FALLBACK**, positive sacrificed for robustness |
| G1 `16x2056x2312` P8 / P16 / T2 | 1.097x / 1.492x / 1.182x | 0.996x / 0.968x / 0.996x | **FALLBACK**, wins sacrificed |
| G3 `256x4096x4104` all configs | 1.116–1.765x | 1.105–1.77x | ENABLE, retained |
| Holdout `12x2304x2560` P8 | 1.621x | 1.017x | FALLBACK, win sacrificed (q=6<8) |
| Holdout `48x2048x2368` ALL24 | 0.959x | 1.120x 5p noise / path-neutral (fallback) | FALLBACK, A loss removed |
| Holdout `96x2304x2528` ALL24 | 1.148x | 1.003x | FALLBACK, modest win sacrificed |
| Holdout `24x2048x2368` ALL24 | 0.955x | 0.954x 5p; 9p 1.039x | FALLBACK, neutral |
| Strided holdout `48x...` P8 | 0.991x | 0.948x 5p; 9p 0.997x | noise confirmed, no regression |
| Non-target `32x4096x1000` P8 | — | 0.917x 5p batch; 0.999x 9p single | noise confirmed, no regression |

No 0.524x/0.821x-type severe regression remains in Candidate B's enabled domain; all enabled rows are ≥1.058x P8 and ≥1.094x ALL24 in the final matrix. Remaining sub-1.0 medians are fallback/out-of-domain same-path measurement noise (documented with U-U noise floor) or holdout/fallback trade-offs explicitly accepted.

## R. Final performance mechanism explanation

1. **Why do some plain-weight cases benefit from active B-copy?** Direct plain B uses row stride `LDB=N` (9–16 KB strides), so the BRGEMM direct path streams K rows far apart; the existing copy kernel builds a compact `LDB=64` panel once per `(M_chunk,N_chunk,K_chunk)`, after which BRGEMM reads contiguous panels with better spatial locality and address-generation behavior. Measured software bytes/calls and config changes are direct evidence; improved cache/prefetch efficiency is a microarchitectural interpretation, not PMU-proven.
2. **What does compact LDB change?** Row-to-row stride falls from `N*4` bytes to 256 bytes (64 f32), the per-thread buffer is 256 KiB (fits L2), and the panel address span shrinks from the full B row span to a compact contiguous panel; direct-path strided span and conflict sensitivity remain hypotheses without miss counters.
3. **Which access behaviors improve?** Contiguous B panel loads in BRGEMM, lower address stride and TLB/page working-set per panel, and reuse of the compact panel across the M block; copy itself still reads original strided B once per chunk.
4. **Why can extra copying improve performance?** Because direct-path strided reads cost more than the extra copy traffic and re-read when B is large (W>L3) or stride-hostile; copy is amortized over M rows within an M chunk and across the block's compute. With `M=2`, q≈1, copy only wins when W exceeds cache (`2x4096x4104` 1.067–1.159x).
5. **Why do small-M and high-thread cases regress?** With small M and L3-resident B, repeated steady-state direct reads hit cache; extra copy read/write traffic, parallel copy tasks, per-thread 256 KiB scratch, and synchronization/imbalance dominate the small compute (worst 2x2048x2304 ALL24 0.524x A). E8 lower per-core throughput amplifies copy overhead; P16/MIX16 differ due to SMT/E-core stragglers; core-type and frequency effects are inferred, not counter-proven.
6. **How do M_chunks affect repeated copy cost?** Copy bytes scale linearly with `M_chunks` (`M_chunks*N_chunks*K*wei_n_blk*4`), as confirmed for 256x4096x4104 (8 chunks → 545 MB copies P8; still 1.138x) and 255x2056x2368 (M_chunks=8/2 → 1.163x/1.233x). Large M amortizes repeated copies via much higher q; small M with M_chunks>1 can be penalized (policy uses actual M_chunks in q).
7. **How does cache residency affect benefit?** Warm cache-resident B is the adverse regime; cold/rotating weights reduce direct-path advantage and the copy path becomes relatively better (section H). Candidate B uses span vs L3 estimate to distinguish cache-resident vs streaming regions.
8. **Why is the final strategy more robust?** It preserves all target/large-W winners (all ENABLE rows ≥1.058x P8 / ≥1.094x ALL24; target 12/12 positive), removes all severe/moderate A negatives on discovery (worst 0.478→1.0), and falls back via general cost conditions, not shape lists; holdout shows overall positive with no confirmed enabled-domain regression.
9. **Which conclusions have direct evidence?** Source/config/blocking/LDB/scratchpad/copy call/byte counts, paired timer speedups, FP64/guard/canary/ASan/concurrency/upstream tests, error/tolerance results, and binary/source provenance.
10. **Which remain microarchitectural hypotheses?** Exact L1/L2/L3 miss reductions, TLB misses, IPC, DRAM bandwidth, core-type cause of E8/MIX16 behavior, and exact frequency/turbo contributions; no PMU is available and none of these are quantified.

## S. Accepted limitations

- Single physical hardware host (i7-14650HX); no other AVX2 CPU; WSL2 same-CPU would not be independent hardware; cross-hardware performance generalization is not claimed.
- No PMU/perf; no Linux/GCC/Clang/UBSan/TSan/TBB runtime; Windows/MSVC/OpenMP vcomp only; 64 MiB flush is an approximation, not proven complete cache eviction.
- L3 estimate uses `get_per_core_cache_size(3)*hardware_concurrency()` (30 MiB here); on hybrid CPUs oneDNN's `get_num_cores()=12` is an imperfect physical-core proxy used only for oversubscription threshold; on unknown cache/topology the cost gate keeps prior M2 behavior (documented fallback).
- Sub-ms shapes have non-trivial process/thermal/address-layout noise; U-U median noise floor 0.972–1.026 in 9-pair checks; single-pair outliers up to ±20% exist; fallback shapes can show apparent ±5–12% paired medians in 5-pair batch runs despite identical config/path (rechecked single-shape).
- Costs: copy kernel JIT adds ~4–6 µs on cold/cached creation hits; scratchpad grows to `nthr*262,784+256 B` (6.3 MB ALL24); one-shot tiny-work shapes pay copy creation without amortizing it; threshold tradeoffs sacrifice some small-M P8/P16 wins including holdout `12x2304x2560` P8.
- Holdout strided `96x2304:2304x2528` ALL24 5-pair result had wide range (0.84–1.44, fallback path B 1.197x); treated as inconclusive noise, not re-tuned.
- Build-dir verbose version strings reflect configure-time HEAD (`f44af7fa` for m4-b-release, `4db28466` for win-* incremental builds); binary SHA256 and diagnostics/source commits are authoritative provenance.
- Cross-platform template `scripts/project05/run_m4_cross_platform_template.sh` was not executed (no Linux distribution); it is provided for future independent verification only.

## T. Local Git commit SHAs

- Base (M3 final record): `f44af7faf66f8228c545ed656eb9e44a5895ae83`.
- Candidate B core source: `f5bbea8b63fac3cc7512b785fde489a1b649a205` (`cpu: x64: gate AVX2 f32 matmul B-copy policy by cache and compute cost`).
- M4 tools/scripts/datasets/evidence checkpoint: `b1c2ac4c1384771666c1c75cba36280615592667` (`project05: add M4 audit datasets, probes, and B-policy regression expectations`).
- M4 report/state/performance/evidence commit: `e223cd703e111aaa79dcaa4540f6b3012f066d32` (`docs: record PROJECT 05 M4 performance audit, policy evidence, and state`); the final SHA-record follow-up commit is the HEAD after this update on `project05/main` (local-only; no push, no Release tag).
- Working tree checks: `git diff --check` clean; only M4 source/tools/docs/evidence tracked; `.idea/` remains untracked pre-existing; no build artifacts or temp files committed.

## U. M5 final review preparation

- Reproducible artifacts: independent U/A/B build dirs and source worktrees; binary SHA256 list; frozen dataset hashes; raw per-pair logs and paired CSVs; model/decision CSVs; regression logs; cross-platform template.
- Review focus: confirm B source diff only in `brgemm_matmul_utils.cpp`, initialization ordering (post-heuristic, pre-LDB/aux), unknown-cache fallback, verbose diagnostic is opt-in, threshold rationale/cross-hardware caveats, holdout trade-offs, and no upstream test/tolerance weakening.
- Open items for M5 (not blocking M4): real Linux/GCC/Clang ASan/UBSan/TSan and second AVX2 hardware validation; adaptive threading out of scope; upstream PR overlap remains monitoring-only (no PR created).

## V. Final conclusion

**PASS — READY FOR M5 FINAL SOURCE AUDIT.**

M4 established three independent source/build versions, froze Discovery/Holdout/Final Regression sets before policy design, reproduced all M3 adverse samples with 7-pair runs, built and validated a cache/cost-gated Candidate B, reran the complete correctness/memory/concurrency/ASan/upstream regression suite on the new source (all PASS, no tests or tolerances weakened), and completed the frozen-strategy performance audit. Candidate B removes the severe 0.524x/0.821x G4 regressions and the G1 ALL24/E8/MIX16 losses via general cache-resident/compute-amortization/oversubscription conditions while retaining all 12 target shapes (12/12 ≥1.123x P8, ≥1.137x ALL24), all 52/47 enabled final-matrix rows (≥1.058x P8 / ≥1.094x ALL24), and positive Holdout generalization (12/15 and 10/15 ≥1.05x; no enabled-domain regression). Known limitations and deliberate small-M win sacrifices are documented; no shape blacklists, product-name checks, or benchmark-specific rules exist. Nothing pushed; no Release tag; work stops here pending M5 authorization.
