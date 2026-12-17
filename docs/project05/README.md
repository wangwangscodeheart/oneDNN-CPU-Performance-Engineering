# PROJECT 05 — 基于 oneDNN 的 CPU 微架构感知矩阵计算执行策略优化

**正式英文名称**：Microarchitecture-Aware AVX2 FP32 MatMul Execution Policy Optimization

**项目定位**：基于成熟开源计算库 oneDNN 的真实 CPU 执行路径增强，面向 AVX2 FP32 Plain-Weight BRGEMM MatMul，设计 Shape-aware、Cache-aware、Cost-aware 的 B-buffer 启用策略。本项目不是从零实现 GEMM 或 oneDNN，也不是 benchmark 演示；自主成果集中在 CPU 计算执行策略及其验证体系。

## 1. 上游来源与固定版本

- 上游仓库：`https://github.com/uxlfoundation/oneDNN`
- 固定基线 Tag：`oneDNN v3.14.2`
- 固定基线 Commit：`4db284662a37cf46401655b5ee99391d9de52c00`
- 本地分支：`project05/main`（保留完整上游 Git 历史、LICENSE、NOTICE、贡献者信息和第三方许可证）
- 说明：上游 `v3.14.2` 的 `CMakeLists.txt` 仍声明 `PROJECT_VERSION "3.14.1"`，因此 oneDNN verbose 版本字符串显示 `v3.14.1 (commit 4db28466...)`。这是上游 Tag 细节，不是本地修改。

## 2. 自主开发范围（准确边界）

本项目**没有**：

- 从零开发 oneDNN；
- 从零实现 BRGEMM；
- 新增 JIT Microkernel 或重写 SIMD 指令生成；
- 改动 Xbyak/BRGEMM/Blocking Heuristic 实现；
- 实施自适应线程调度；
- 修改公开 API/ABI；
- 针对 benchmark 名称、CPU 型号字符串或固定 shape 列表编写特判。

本项目**实际完成**：

- 仅修改一个 oneDNN 核心源文件：`src/cpu/x64/matmul/brgemm_matmul_utils.cpp`
- 相对固定上游最终差异：**+172 行 / -0 行**（纯插入；M2 基线 `b0a357a25d` 为 +62/-0；M4 `f5bbea8b63` 为 +166/-0；M5 `fd6b6179b3` 加入 cache 信息未知时的保守回退，净增 6 行）
- 在现有 AVX2 FP32 Plain-Weight MatMul 路径上增加成本感知的 B-copy（`use_buffer_b`）启用门控；
- 建立独立 FP64 参考、数值/边界/布局/属性矩阵、guard-page/canary、ASan、并发、上游 gtest/benchdnn 回归与配对性能验证资产；
- 提供可复现 CLI Demo 与正式交付证据。

## 3. 实际性能问题

对于 AVX2 FP32 Plain-Weight (`ab/ab/ab`) MatMul，上游在非 2 的幂且 `N % 8 == 0` 的大 N 形状上默认直接读取 plain B（`LDB = N`，行跨度约 9–16 KB）。已有的紧凑 B-copy 路径（`use_buffer_b=true`，`LDB = wei_n_blk = 64`，每次执行按 `(M_chunk, N_chunk, K_chunk)` 复制到每线程 256 KiB scratchpad）仅对 2 的幂 N、SIMD tail 等路径默认启用。

在部分目标工作负载（例如 `32x4096:4096x4104`、`32x4096:4096x3072`）上，直接大跨度读取 B 明显慢于紧凑复制路径；但盲目的强制复制会在小 M、权重可驻留 L3 或高线程配置下引入净回退（M2 历史最差约 0.52x–0.85x）。

## 4. 原有执行路径与优化后执行策略

调用链：

`dnnl_matmul_primitive_desc_create` → `matmul_desc_init` → `get_matmul_impl_list` → `brgemm_matmul_t<avx2>` → `init_brgemm_matmul_conf` → `compute_blocking_heuristic` → **（本项目新增）成本感知 B-copy 门控** → `LDB = get_actual_LDB()` → `init_aux_values` → `init_scratchpad(buffer_b)` → JIT copy kernel → `execute_body` → `parallel()`。

新增逻辑位于：

- `is_avx2_f32_plain_b_copy_domain(...)`（`brgemm_matmul_utils.cpp:1685`）
- `avx2_f32_plain_b_copy_cost_t` / `evaluate_avx2_f32_plain_b_copy_cost(...)`（`brgemm_matmul_utils.cpp:1715` / `1739`）
- `should_enable_avx2_f32_plain_b_copy(...)`（`brgemm_matmul_utils.cpp:1800`）
- `init_brgemm_matmul_conf(...)` 中的门控插入（`brgemm_matmul_utils.cpp:2703–2721`）与 opt-in verbose 诊断（`brgemm_matmul_utils.cpp:2893–2922`）

门控只在 `compute_blocking_heuristic` 之后、`LDB` / `set_B_flags` / `init_aux_values` / `init_scratchpad` 之前，将 `use_buffer_b` 由 `false` 单方向翻转为 `true`，不改变 blocking、copy kernel、BRGEMM kernel、scratchpad 公式或公开 API。

## 5. 成本感知谓词与回退契约

适用域（全部满足才可能启用）：

- ISA 为 `avx2`，所有数据类型为 FP32（src/weights/dst/acc）；
- 2D、`batch == 1`、静态维度、非 GEMV；
- src/weights/dst 均为 plain 布局，排除 blocked/prepacked/transposed A/B/treat_A_as_plain；
- 默认属性：无 bias/reduce/sum/eltwise/binary/scales/decompression/sparse/s8s8 compensation/zero points；
- 三个 submemory 的 `offset0() == 0`；
- `2 <= M <= 256`、`N >= 2304`、`K >= 2048`、`N % 8 == 0`、N 非 2 的幂。

成本条件：

- 估算 B 跨度 `span_bytes = (K-1)*B_row_stride + N*sizeof(float)`；
- 估算 L3 容量 `l3_bytes = get_per_core_cache_size(3) * hardware_concurrency()`；
- 计算强度 `q = FLOPs / copy_bytes`，其中 `copy_bytes = M_chunks * N_chunks * K * wei_n_blk * 4`；
- 若缓存/拓扑信息不可用（`per_core_l3 == 0` 或 `hardware_concurrency() == 0`），保守回退，不启用 B-copy；
- 若 `span_bytes > l3_bytes`（权重工作集超出 L3 估计），启用复制（返回 profitable）；
- 否则（可驻留缓存）仅当 `q >= 8` 时启用；当 `nthr > get_num_cores()`（超订阅，本机 `get_num_cores()=12`）时阈值翻倍为 `q >= 16`。

回退契约：不满足适用域或成本条件时，`use_buffer_b` 保持上游原值，`LDB/blocking/scratchpad/copy kernel/JIT 描述符/执行地址` 与固定上游一致，可由同一份模型数据逐行验证（最终源码 vs M4 B：P8/ALL24 184/184 行配置完全一致）。

## 6. 性能机制分析（区分证据与推断）

- **直接证据**：配置、`LDB`、scratchpad、copy 调用次数与复制字节数（软件计数模型）、配对 wall-clock 时间、FP64 误差、guard/canary、ASan、并发正确性。
- **机制解释**：紧凑复制将 B 的逐行跨度从 `N*4`（例如 16,416 B）降低到 256 B，使 BRGEMM 连续读紧凑面板；对超出 L3 或跨度不利的大 B，复制带来的局部性收益可覆盖复制成本；对小 M、可驻留 L3 的工作集，额外复制读写与线程/同步成本占主导，直接路径更优。
- **未直接证明的微架构假设**：精确 L1/L2/L3 miss、TLB miss、IPC、DRAM 带宽、核心类型/频率贡献。本机无 PMU/perf 计数器，未伪造或推断为直接测量事实。

## 7. 最终性能成绩（详见 DELIVERY_REPORT.md / PERFORMANCE.md）

单机环境：Intel Core i7-14650HX（8 P-core with SMT + 8 E-core，24 逻辑 CPU，30 MB L3），Windows 11，MSVC 19.44，OpenMP vcomp 2.0，有效 ISA `avx2_vnni`，FP32 MatMul 实现 `brg_matmul:avx2`；`benchdnn --mode=P --max-ms-per-prb=100 --dt=f32 --stag=ab --wtag=ab --dtag=ab`，交替配对进程，paired speedup = 每对 `base_min / cand_min` 的中位数。

| 数据集（源码） | 线程 | 样本 | ENABLE / 回退 | 中位数 | 最不利结果 |
|---|---|---:|---:|---:|---:|
| 目标集 12 shapes（M4 B `f5bbea8b63`，M5/M6 配置等价） | P8 | 5 pairs | 12/12 ENABLE | 1.572x | 1.123x |
| 目标集 12 shapes（同上） | ALL24 | 5 pairs | 12/12 ENABLE | 1.479x | 1.137x |
| Holdout 独立验证 15 domain shapes（同上） | P8 | 5 pairs | 12 ENABLE / 3 回退 | 1.327x | 0.982x |
| Holdout 独立验证 15 domain shapes（同上） | ALL24 | 5 pairs | 10 ENABLE / 5 回退 | 1.130x | 0.954x |
| 冻结最终回归矩阵 92 shapes（同上） | P8 | 5 pairs | 52 ENABLE / 6 FALLBACK / 34 OUT_OF_DOMAIN | 1.1305x | 0.900x（域外小形状噪声） |
| 冻结最终回归矩阵 92 shapes（同上） | ALL24 | 5 pairs | 47 ENABLE / 11 FALLBACK / 34 OUT_OF_DOMAIN | 1.1165x | 0.909x（域外小形状噪声） |
| ENABLE 子集（最终回归矩阵） | P8 | 52 | 52/52 ≥ 1.058x | 1.496x | 1.058x |
| ENABLE 子集（最终回归矩阵） | ALL24 | 47 | 47/47 ≥ 1.094x | 1.488x | 1.094x |
| 最终源码定向复测 11 shapes（`fd6b6179b3`） | P8 | 5 pairs | 按形状 ENABLE/FALLBACK | 目标3 中位 1.221x；回退5 中位 1.016x | 回退最低 0.985x；域外 1.005–1.010x |
| 最终源码定向复测 11 shapes（`fd6b6179b3`） | ALL24 | 5 pairs | 按形状 ENABLE/FALLBACK | 目标3 中位 1.667x；回退5 中位 1.009x | 回退最低 0.940x（同路径 5-pair 噪声；9-pair 单形状 0.964x） |

注意：M4 报告的 1.572x/1.479x 是 **12 个目标形状集合**的中位数；M5 报告的 1.1305x/1.1165x 是 **92 个最终回归形状集合**的中位数。二者数据集合不同，不是矛盾。M5 报告中“ALL24 ENABLE 49/49”是统计口径错误：49 是全部 92 行中 `speedup >= 1.094` 的行数，其中包含 2 个非 ENABLE 行（`48x2048:2048x2368` FALLBACK 1.120x、`1x4096:4096x4096` OUT_OF_DOMAIN 1.109x）；真实 ENABLE 行数为 **47/47**，与 M4 一致。详细解释见 `DELIVERY_REPORT.md` 第 C/K 节。

## 8. 正确性、内存安全与并发验证

- 独立 FP64 参考：FP64 累加 + 误差界 `tol = 4*K*u*sum(|A*B|) + 1e-30`（`u=2^-24`；subnormal 模式使用更严格 floor），未放宽容差；59 项探针检查（30 参考 + 24 数值模式 + 3 基线性 + 2 项已记录的 upstream non-zero offset 仅基线=candidate 同失败），目标/边界/尾块/大形状全部通过；最终源码最大 `max_tol_ratio = 0.00768894`。
- 数值模式：identity、全正、全负、混合符号、强抵消、subnormal 输入/输出、NaN/+Inf/-Inf；重复执行 bitwise 一致、权重内容变化后结果正确、输入 A/B 未被修改。
- 形状/布局/属性：M/N/K 阈值及 ±1、二次幂、N/K tail、M_chunks 1/2/3/4/7/8、plain、padded stride、GEMV、transposed、prepacked、blocked、runtime dims、batch/3D、bias、post-ops、scales、zero points、sparse、decompression；非域路径保持原行为；非零 submemory offset 是上游既有不支持项，策略通过 `zero_offset` 排除。
- 内存安全：guard-page（A/B/C，start/end，含 tail/M_chunks/padding）69 行 + 非对齐合法地址 3 行 + user scratchpad 10 行，共 82/82 PASS；canary 与输入不变性通过；ASan（宿主 C++ 插桩，负向控制可检出 heap-buffer-overflow）PASS；JIT 机器码不在 ASan 插桩范围内，由 guard/canary 与地址分析覆盖。
- 并发：7/7 场景 PASS（独立 primitive、合法共享 primitive + 独立 user scratchpad、内部 OpenMP 1/2/8/24 线程、fallback 场景），输出与 canary 校验通过；未测试上游契约禁止的共享 library scratchpad/共享 user scratchpad 并发用法。
- 回归：最终源码 Release/Debug `test_matmul` 47 passed/17 skipped，`test_gemm_f32` 117 passed/2 skipped，`api-c` Release/Debug exit 0；benchdnn smoke 2/2 PASS（目标 + 非域）；M4 B 上完整 216/216（36 用例 × 6 线程配置）、benchdnn smoke 250（131 passed/113 skipped/6 mistrusted，均 ref_int8 与策略无关）、shapes_2d 10/10、bitwise 4/4。

## 9. 构建命令（Windows / MSVC / CMake）

在仓库根目录执行（路径相对，不依赖 D 盘绝对路径）：

```powershell
cmake -S . -B build/win-release -G "Visual Studio 17 2022" -A x64 `
  -DCMAKE_BUILD_TYPE=Release -DONEDNN_BUILD_TESTS=ON -DONEDNN_BUILD_EXAMPLES=OFF `
  -DONEDNN_GPU_RUNTIME=NONE -DONEDNN_CPU_RUNTIME=OMP -DONEDNN_LIBRARY_TYPE=SHARED
cmake --build build/win-release --config Release
```

Debug 构建：将 `build/win-release` 改为 `build/win-debug`，`CMAKE_BUILD_TYPE=Debug`，构建时用 `--config Debug`。

运行测试：

```powershell
.\build\win-release\tests\gtests\Release\test_matmul.exe --gtest_brief=1
.\build\win-release\tests\gtests\Release\test_gemm_f32.exe --gtest_brief=1
.\build\win-release\tests\Release\api-c.exe
```

## 10. 可复现 Demo

Demo 实际调用构建后的 oneDNN 动态库，并与从仓库固定上游 commit `4db284662a37cf46401655b5ee99391d9de52c00` 自动构建的干净基线 DLL 对比。首次运行若本地没有基线构建目录，会在 `build/` 下通过 Git worktree 构建干净基线（不修改工作区跟踪文件），或通过 `-BaselineDll` 指定已构建的干净基线 DLL。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\run_demo.ps1 -OutDir build\demo-evidence
```

Demo 展示：CPU 型号/逻辑 CPU/缓存、有效 ISA、oneDNN 版本、MatMul 实现、输入形状、基线/优化配置（含 scratchpad）、B-buffer 策略命中/回退、实际耗时、加速比与 FP64 数值正确性。默认展示三类负载：

1. 稳定正收益目标：`32x4096:4096x4104`（B-copy ENABLE）。
2. 历史负收益当前正确回退：`2x2048:2048x2304`（FALLBACK，保持上游直接路径）。
3. 非目标行为不变：`64x2048:2048x2048`（2 的幂 N，上游既有路径，新策略不适用）。

Demo 是单次演示流程，不是正式基准；正式性能统计以 `DELIVERY_REPORT.md` 和 `PERFORMANCE.md` 为准。最终源码实测 Demo 输出见 `docs/project05/evidence/m6/demo/demo_results.txt`。

## 11. 已接受的软硬件限制

- 仅在一台物理主机验证：Intel Core i7-14650HX（Windows 11，MSVC 19.44，OpenMP vcomp 2.0，AVX2/VNNI；无 AVX-512/AMX）。不声称其他 AVX2 CPU 获得相同收益。
- 无硬件 PMU/perf 计数器；无 Linux/WSL 发行版、GCC/Clang/UBSan/TSan/TBB；跨平台 POSIX 模板 `scripts/project05/run_m4_cross_platform_template.sh` 未执行，不构成验证证据。
- 阈值 `q >= 8/16` 与 `N >= 2304`、`K >= 2048`、`M <= 256` 为固定主机上的经验边界，通过通用成本条件而非 shape 黑名单实现；单机之外可能非最优。
- `l3_bytes` 使用 `hardware_concurrency()`（24 逻辑 CPU）而非进程亲和掩码；`get_num_cores()=12` 在混合核 CPU 上只是物理核近似代理，仅用于超订阅阈值。
- 小 M、可驻留 L3 的工作集存在有意的保守回退，牺牲了部分小 M 正收益（如 holdout `12x2304:2304x2560` P8）以移除严重回退。
- 复制路径增加每线程 256 KiB scratchpad、copy kernel JIT 与创建成本（缓存创建约 +4–6 µs，冷创建约 0.38–0.47 ms）；小任务一次性调用可能不摊销。
- ASan 只覆盖 C++ 宿主代码，JIT 机器码未插桩；非零 submemory offset 仍为上游既有不支持项，zero-point f32 仍被上游拒绝。
- opt-in verbose 在 cache 信息未知的保守回退时沿用 `reason=cache_resident_low_compute` 字符串，但 `l3_bytes=0`、`min_flops_per_copy_byte=0.0` 可区分；仅诊断文案问题，不影响执行策略。

## 12. 正式报告与证据入口

- 最终统一交付报告：`docs/project05/DELIVERY_REPORT.md`
- 性能基线与统一统计：`docs/project05/PERFORMANCE.md`
- 源码终审账本：`docs/project05/audit/SOURCE_AUDIT_LEDGER.json`
- 需求追溯：`docs/project05/audit/REQUIREMENTS_TRACEABILITY.json`
- 最终验收摘要：`docs/project05/audit/FINAL_ACCEPTANCE_SUMMARY.json`
- 历史阶段报告（过程证据）：`PROJECT05_M0_REPORT.md`、`PROJECT05_M1_DESIGN.md`、`PROJECT05_M2_IMPLEMENTATION.md`、`PROJECT05_M3_HARDENING.md`、`PROJECT05_M4_PERFORMANCE_AUDIT.md`、`PROJECT05_M5_FINAL_AUDIT.md`
- M6 证据索引：`docs/project05/evidence/m6/README.md`
- M4 冻结数据与原始日志：`docs/project05/evidence/m4/`
- 测试脚本与工具：`scripts/project05/`、`tools/project05/`
