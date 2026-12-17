# PROJECT 05 最终统一工程交付报告

**项目名称**：oneDNN-CPU-Performance-Engineering（内部代号：老五，PROJECT 05）

**正式中文名称**：基于 oneDNN 的 CPU 微架构感知矩阵计算执行策略优化

**正式英文名称**：Microarchitecture-Aware AVX2 FP32 MatMul Execution Policy Optimization

**阶段**：M6 Final Delivery & Repository Freeze

**日期**：2026-12-17

---

## A. 项目定位及自主开发范围

本项目是在成熟开源计算库 oneDNN（固定上游 `v3.14.2`）的真实 x86-64 CPU 执行路径上进行的性能工程增强。自主成果主要是 **AVX2 FP32 Plain-Weight BRGEMM MatMul 的 Shape-aware / Cache-aware / Cost-aware B-buffer 启用策略及其验证体系**。

明确的范围边界：

- 没有从零开发 oneDNN；
- 没有从零实现 BRGEMM；
- 没有新增 JIT Microkernel，没有重写 SIMD 指令生成、Xbyak、BRGEMM 或 Blocking Heuristic；
- 没有实施自适应线程调度；
- 没有修改公开 API/ABI；
- 没有针对 benchmark 名称、固定 shape 列表、CPU 型号字符串编写特判；
- 没有实施第二项性能优化（AVX-512/BF16/INT8/GPU 优化等均不在范围内）。

自主核心修改只有：

- `src/cpu/x64/matmul/brgemm_matmul_utils.cpp`
- 相对固定上游最终差异：**+172 行 / -0 行**（纯插入，无删除）

## B. 上游版本及最终源码版本

- 上游仓库：`https://github.com/uxlfoundation/oneDNN`
- 固定上游 Tag：`v3.14.2`
- 固定上游 Commit：`4db284662a37cf46401655b5ee99391d9de52c00`
- 本地分支：`project05/main`
- 完整上游 Git 历史、Tag、LICENSE、NOTICE、贡献者历史、第三方许可证均保留；未重写历史、未 force push、未向 upstream 推送。

核心源码版本演进：

| 阶段 | Commit | 核心源码状态 |
|---|---|---|
| 固定上游 | `4db284662a37cf46401655b5ee99391d9de52c00` | 无自主修改 |
| M2 形式化实现 | `b0a357a25dddba1986ab241477d6f8293cd1a7f3` | `brgemm_matmul_utils.cpp` +62/-0：域谓词与 B-copy 启用逻辑 |
| M4 Candidate B | `f5bbea8b63fac3cc7512b785fde489a1b649a205` | 最终核心文件 +166/-0：加入 cache/成本门控 |
| M5 最终本地源码 | `fd6b6179b3ee2210dae53923f2f4c73b37d9fd5b` | 最终核心文件 +172/-0：加入 cache 信息未知时的保守回退（净 +6 行；`git diff f5bbea8b63..fd6b6179b3` 为 +9/-3） |
| M6 最终交付 | annotated Tag `project05-v1.0.0` 指向的封板提交（见 Q 节） | 核心源文件不再改变；`git rev-parse HEAD:src/cpu/x64/matmul/brgemm_matmul_utils.cpp` = `d65474fdb399c11b5ba15a4f545b301ddf11dc70` |

说明：M5 报告 Phase A 写“核心源码 +166/-0”，那是 M4 Candidate B 的数字，未反映 M5 自身加入的 cache-unknown 回退。以真实最终 Git diff 为准：**+172/-0**。

最终 Release 构建（`build/win-release`）DLL SHA256：`308D1BBF849CC989DEF3FD871849540C4AA6757E408D5DCCBBF7AEF5B31F4903`；Debug 构建（`build/win-debug`）DLL SHA256：`09639C8BCA0C002387E34B130CC0EA6179A754733995A36E2C469ABD4A1B3082`。

## C. 实际核心源码修改

文件：`src/cpu/x64/matmul/brgemm_matmul_utils.cpp`（唯一 oneDNN 核心源文件修改；无头文件、JIT、Xbyak、blocking、测试或公共头文件修改）。

新增 include：`<thread>`、`"common/verbose.hpp"`。

新增/修改函数：

1. `is_avx2_f32_plain_b_copy_domain(...)`（行 1685 起）：适用域谓词。
2. `avx2_f32_plain_b_copy_cost_t`（行 1715 起）：成本模型结构。
3. `evaluate_avx2_f32_plain_b_copy_cost(...)`（行 1739 起）：span/L3、q、超订阅阈值、cache-unknown 保守回退。
4. `should_enable_avx2_f32_plain_b_copy(...)`（行 1800 起）：域谓词 && 成本门控。
5. `init_brgemm_matmul_conf(...)` 内插入：
   - 行 2703–2721：在 `compute_blocking_heuristic` 之后、下游 `LDB/set_B_flags/init_aux_values/init_scratchpad` 之前，`zero_offset` 检查 + 门控调用，仅将 `use_buffer_b` 从 `false` 翻转为 `true`；
   - 行 2893–2922：opt-in `ONEDNN_VERBOSE=dispatch` 诊断输出（`:enabled` / `:fallback`），仅创建期打印，未开启时无运行时影响。

核查结论：

- 无临时实验环境开关；唯一环境相关逻辑是 oneDNN 既有 opt-in verbose 诊断；
- 无 benchmark 名称/路径/机器型号特判；数值阈值是通用策略参数并有注释说明经验边界；
- 无 API/ABI 签名变化；
- 原有路径保留：不满足域或成本条件时 `use_buffer_b` 保持上游原值，后续配置与上游一致；
- `zero_offset` 守卫排除上游本身不支持的 non-zero submemory offset 场景；
- 配置初始化顺序正确：`use_buffer_b` 翻转发生在 blocking heuristic 之后，所有下游消费者都在其后派生。

## D. 原始性能问题与研究过程

- **M0**：建立固定基线 `v3.14.2`、环境/CPU/ISA 证据、构建与上游测试基线、dispatch 路径与候选方向（`docs/project05/PROJECT05_M0_REPORT.md`）。
- **M1**：确认 AVX2 FP32 MatMul 分派到 `brgemm_matmul_t<avx2>`（实现 `brg_matmul:avx2`）；确认 plain-weight 且非 2 的幂 N 的大 N 场景上游 `use_buffer_b=false`（直接 `LDB=N` 读取）而紧凑 B-copy 路径可显著改善大工作集/不利跨度读取；在隔离诊断构建上完成直接 vs 复制、blocking/线程/M_chunks/生命周期/预打包参照实验（`PROJECT05_M1_DESIGN.md`）。
- **M2**：形式化实现域谓词与 B-copy 启用；完成配对目标性能、正确性/guard/ASan 初版验证（`PROJECT05_M2_IMPLEMENTATION.md`）。
- **M3**：独立 FP64 数值/布局/属性/形状边界/内存安全/ASan/并发/上游回归加固；发现小 M、权重可驻留 L3 或高线程/异构核配置下存在明显回退（如 `2x2048x2304` ALL24/P8 约 0.52x/0.82x，G1 `16x2056x2312` E8/MIX16/ALL24 约 0.85x/0.84x/0.95x），记录为待 M4 处理的性能域问题（`PROJECT05_M3_HARDENING.md`）。
- **M4**：冻结 Discovery/Holdout/Final Regression 集合（freeze 时间 `2026-12-17T11:59:17Z`，早于 Candidate B 设计；`evidence/m4/datasets/FREEZE_MANIFEST.md`）；建立成本模型，在 Discovery 上比较 V1/V2/V3 三个机制变体，冻结 V2 为 Candidate B（cache/成本门控）；在 Holdout 上独立验证；复现并关闭历史负收益样本；完成最终 92-shape P8/ALL24 配对矩阵与 7/9-pair 负样本/噪声检查；在 B 源码上重跑完整回归（`PROJECT05_M4_PERFORMANCE_AUDIT.md`）。
- **M5**：最终源码审计（100% 自主核心源码与工具/脚本/文档），发现并修复 P3 健壮性问题 M5-01（cache/topology 不可用时默认 `profitable=true` 会启用复制；改为 `profitable=false` 保守回退），重算性能统计（`PROJECT05_M5_FINAL_AUDIT.md`）。
- **M6**：最终交付核验、性能统计口径纠错（ALL24 ENABLE 47/47，而非 49/49）、最终源码定向复测与配置等价证明、边界测试矩阵统一、Demo、中文项目说明、统一交付报告、仓库清理、推送与 annotated Tag。

## E. 最终成本感知策略

适用域（`is_avx2_f32_plain_b_copy_domain`）：

- `bm_conf_utils.is_f32()` 且 `bgmmc.isa == avx2`；
- `ndims == 2`、`batch == 1`、非 GEMV、静态 M/N/K；
- `src_dt/wei_dt/dst_dt/acc_dt == f32`；
- src/weights/dst 均为 plain 布局，非 blocked/prepacked、非 transposed A/B、非 treat_A_as_plain；
- 无 bias/reduce/sum/eltwise/binary/src/wei/dst scales/wei decompression/packed sparse/s8s8 compensation/zero points；
- `src/weights/dst` 的 `offset0() == 0`；
- `2 <= M <= 256`、`N >= 2304`、`K >= 2048`、`N % 8 == 0`、N 非 2 的幂。

成本门控（`evaluate_avx2_f32_plain_b_copy_cost`）：

- `M_chunks = div_up(M, M_blk * M_chunk_size)`，`N_chunks = div_up(N, N_blk * N_chunk_size)`，`K_chunks = div_up(K, K_blk * K_chunk_size * brgemm_batch_size)`；
- `wei_n_blk` 按上游等价规则处理（当 `wei_n_blk > N_blk && N != N_blk` 时按 cacheline 粒度向上取整）；若 chunks、`wei_n_blk` 或 `copy_bytes` 非正，函数提前返回结构体默认值；该保护分支在正常初始化顺序下（`compute_blocking_heuristic` 后 blocking/wei_n_blk 均为正）不可达，M5/M6 审计确认不构成可达缺陷；
- `flops = 2*M*N*K`；`copy_bytes = M_chunks * N_chunks * K * wei_n_blk * sizeof(float)`；`q = flops / copy_bytes`；
- `per_core_l3 = platform::get_per_core_cache_size(3)`；`total_threads = std::thread::hardware_concurrency()`；
- **Cache 信息未知保守回退**：`per_core_l3 == 0 || total_threads == 0` → `profitable = false`，保留上游直接 plain-B 路径；
- `l3_bytes = per_core_l3 * total_threads`；
- `span_bytes = (K-1) * B_row_stride_bytes + N * sizeof(float)`（使用实际 B 行 stride；若不可用则用 `N*sizeof(float)`）；
- 若 `span_bytes > l3_bytes`（权重跨度超过 L3 估计）→ 启用复制（`profitable = true`）；
- 否则（可驻留 L3 估计）：`min_q = (nthr > get_num_cores()) ? 16 : 8`（`get_num_cores() > 0 && nthr > 0` 条件下判定超订阅）；仅当 `q >= min_q` 时启用，否则回退。

设计说明：

- 该策略不是 shape 黑名单/机器型号特判；阈值 `N>=2304`、`K>=2048`、`M<=256` 与 `q>=8/16` 是在固定主机上基于机制与冻结数据得到的经验边界，不声称对其他 AVX2 CPU 最优；
- Cache/微架构机制解释基于软件配置/复制字节模型与实测 wall-clock，不依赖也不伪造 PMU 计数器。

## F. 完整执行调用链

`dnnl_matmul_primitive_desc_create`
→ `matmul_desc_init`
→ `get_matmul_impl_list`（`src/cpu/matmul/cpu_matmul_list.cpp`）
→ `brgemm_matmul_t<avx2>`（`src/cpu/x64/matmul/brgemm_matmul.*`）
→ `init_brgemm_matmul_conf`（`src/cpu/x64/matmul/brgemm_matmul_utils.cpp`）
→ `compute_blocking_heuristic`（计算 M/N/K blocking、chunks、nthr 等）
→ **新增成本感知门控** `is_avx2_f32_plain_b_copy_domain` + `should_enable_avx2_f32_plain_b_copy`（必要时 `bgmmc.use_buffer_b = true`）
→ `wei_n_blk` 调整 / `LDB = bm_conf_utils.get_actual_LDB()`（`use_buffer_b=true` 时 `LDB=wei_n_blk=64`）
→ `set_B_flags` / `init_aux_values`（chunks、buffer stride、`buffer_b_per_thread_sz`）
→ `init_scratchpad`（book `nthr * buffer_b_per_thread_sz`）
→ JIT copy kernel 创建（仅 `use_buffer_b=true`）
→ `execute_body`：按 `(M_chunk, N_chunk, K_chunk)` 复制到每线程 B buffer，BRGEMM 读取紧凑面板（`LDB=64`）
→ `parallel()` 执行。

回退路径（域不匹配或成本条件不满足）：`use_buffer_b` 保持上游原值（通常 `false`），`LDB/blocking/scratchpad/copy 调用/JIT 描述符` 与上游一致，`execute_body` 走上游直接 plain-B 路径。

## G. 配置一致性及回退契约

验证项：

1. **初始化顺序**：`use_buffer_b` 翻转在 `compute_blocking_heuristic` 之后、`wei_n_blk` 调整/`get_actual_LDB`/`set_B_flags`/`init_aux_values`/`init_scratchpad`/copy kernel 创建之前；只做 `false->true`，从不 `true->false`。
2. **模型逐行一致性**：最终源码构建的 `m2_probe` 对 92 个最终回归形状 × P8/ALL24 共 **184 行**运行 config model，与 M4 Candidate B 的 `model_m4B_config.csv` 比较 `hit/use_buffer_b/blocking/chunks/LDB/wei_n_blk/copy calls/bytes/scratchpad`，**184/184 完全一致（0 mismatch）**。证据：`docs/project05/evidence/m6/model_final_config.csv`。
3. **Cache 信息未知回退动态验证**：在临时诊断 worktree（不修改最终源码；仅在 `platform::x64::get_per_core_cache_size` 对 level 3 加入测试用环境覆盖）中构建 DLL，运行 `m2_probe`：
   - 对照（无覆盖）：`32x4096:4096x4104` 命中 `avx2_f32_plain_b_copy:enabled`，scratchpad=2,102,528 B；
   - 模拟 cache 未知：同形状输出 `avx2_f32_plain_b_copy:fallback`（`l3_bytes=0`, `min_flops_per_copy_byte=0.0`），scratchpad=5,248 B（与干净基线相同），FP64 参考 PASS；
   - `2x2048:2048x2304` 回退，scratchpad=5,248 B。
   证据：`docs/project05/evidence/m6/cacheunknown_config_control.log`、`cacheunknown_config_target.log`、`cacheunknown_reference_target.log`、`cacheunknown_config_neg.log`。
4. **历史源码差异与数据适用性**：M4 B（`f5bbea8b63`）与 M5/M6 最终源码（`fd6b6179b3`）唯一差异是 cache-unknown 分支（+9/-3 行）；本机 cache 查询始终可用，184/184 配置一致；对最终源码执行了 11 个代表性形状（目标/负样本/非目标）P8/ALL24 5-pair 定向复测与 9-pair 单形状负样复测，结果与 M4 配置/路径行为一致。因此 M4 冻结原始数据可用于最终源码的性能统计，但已明确标注其测量源码版本，不将 M4 数据无条件标为最终源码实测；最终源码有独立复测数据。

## H. 数值正确性验证

- **独立 FP64 参考**：`m2_probe` 独立以 FP64 累加计算参考（大输出采用确定性边界采样网格，数值模式与关键项全量/严格检查）；误差界 `tol = 4 * K * u * sum_k |A_ik * B_kj| + 1e-30`，`u = 2^-24`；subnormal 模式使用 `abs_floor = 4*K*denorm_min` 防止掩盖 subnormal 行为；未放宽任何上游容差。
- **最终源码复跑（M6 证据 `evidence/m6/regression/correctness/`）**：
  - 参考/边界/尾部/M_chunks/基线一致性探针：30 参考 PASS + 3 基线一致性 PASS + 8 M_chunks PASS = 41 PASS；2 个 non-zero offset 探针记为 DOCUMENTED（候选与干净基线完全相同的上游既有不支持失败 `max_tol_ratio` 相同；策略通过 `zero_offset` 守卫排除；`test_gemm_f32` 同样有 2 个上游 SKIP）；无候选侧新增失败。
  - 数值模式 4–11（3 个形状 × 8 模式）：24/24 PASS，最大 `max_tol_ratio = 0.00768894`；覆盖 identity、全正、全负、混合符号、强抵消、subnormal 输入、subnormal 输出路径、NaN/+Inf/-Inf；输入 A/B 未修改、重复执行 bitwise 一致、权重内容变化后执行正确。
  - benchdnn 描述符/属性边界 38 例：33 PASS，3 上游 SKIP（dtag_ba/sparse_packed/attr_dropout），2 个上游 zero-point f32 拒绝（`failed:1, unimplemented:1`，候选与基线完全一致；策略谓词排除 zero points）；无新增回归。
  - 配置/scratchpad 矩阵 35 行、同 PD 跨线程 12 行全部 PASS。
- **上游测试（最终源码 Release+Debug）**：`test_matmul` 47 passed/17 skipped/0 failed（Release 与 Debug 相同）；`test_gemm_f32` 117 passed/2 skipped/0 failed（Release 与 Debug 相同）；`api-c` Release/Debug exit 0；`benchdnn` smoke 2/2 PASS。无测试/断言修改，SKIP 不当作 PASS。
- **Candidate B 全量回归（M4，配置等价）**：M2 216/216（36 用例 × 6 线程配置）；M4  correctness/memory/concurrency/ASan/upstream 全部 PASS；benchdnn full smoke 131 passed/113 skipped/6 mistrusted/0 failed（6 MISTRUSTED 均为 `ref_int8:any` zero-trust 用例，0 个涉及策略或 f32 brg_matmul）；shapes_2d 10/10；bitwise 4/4；Debug benchdnn 样例 3/3。

## I. 内存安全及并发验证

- **Guard page / canary（最终源码）**：`evidence/m6/regression/memory/memory_safety.csv` 82/82 PASS：69 个 guard-page 行（A/B/C 前后边界、N/K tails、M_chunks 多分块、多线程、padded plain stride）、3 个非对齐合法指针、10 个 user-managed scratchpad guard 行；`canary_ok=1`、`inputs_unchanged=1`、`pad_modified=0`。guard 区大小使用 `md.get_size()`，覆盖上游布局分配跨度包括合法 padding。
- **ASan（M4 B 证据 `evidence/m4/regression/asan/`）**：MSVC `/fsanitize=address` C++ 宿主插桩已验证（imports/relocations）；最小负向控制证明 ASan 运行时能检测 heap-buffer-overflow 并返回非零（`clean rc=0`, `error rc=1 detected`）；8 个 ASan probe 用例（含 enabled/fallback/guard/user scratchpad/并发）与 2 个 ASan benchdnn 样本均无 ASan 报告。限制：JIT 生成机器码不被 ASan 插桩，由 guard/canary 与源码地址分析覆盖；ASan 不是数据竞争检测器；M5 P3 修复仅增加一个初始化期缓存未知分支，已由最终源码 guard/canary/正确性复跑覆盖，ASan 构建沿用 M4 B 证据并在矩阵中明确标注。
- **并发（最终源码）**：`evidence/m6/regression/concurrency/concurrency.csv` 7/7 场景 PASS（独立 primitive OMP1/OMP8、共享 primitive + 独立 user scratchpad OMP1/2/8/24、fallback small-M），所有 worker 输出、canary、scratchpad 大小/对齐检查 PASS。未测试上游契约明确不支持的用法（共享 library scratchpad 并发、共享同一 user scratchpad、跨线程迁移 library scratchpad）；本机无 TSan，新增代码仅在 primitive 创建期读取局部配置，无全局可变状态。
- **Scratchpad 契约**：启用复制时 `nthr * 262,784 + 256` B（本机 P8 2,102,528 B；ALL24 6,307,072 B）；回退时与上游基线一致（如 5,248 B P8 小形状 / 15,488 B ALL24）。用户 scratchpad guard 检查覆盖整块分配边界。

## J. 边界测试矩阵

统一测试矩阵（逐项含测试目的、命令、源码版本、预期、实际、证据、限制及 PASS/FAIL/SKIP/MISTRUSTED/UNIMPLEMENTED 计数）见：

- `docs/project05/evidence/m6/test_matrix.csv`（20 个测试资产行）

汇总计数（按资产行最近有效运行；不把上游 SKIP/MISTRUSTED 计入 PASS；历史 B 证据与最终源码复跑分别列出）：

| 状态 | 数量 | 说明 |
|---|---:|---|
| PASS | 1135 | 含最终源码回归、gtest/api-c/smoke、guard/concurrency、cache-unknown 模拟、demo、配置等价 184 行（不含性能测量行） |
| FAIL | 2 | 仅 benchdnn 属性矩阵中 2 个上游已有 f32 zero-point 拒绝（baseline=candidate 完全一致，`unimplemented:1 failed:1`，非策略回归） |
| SKIP | 154 | 上游历史 SKIP：gtest 34+4，benchdnn 属性边界 3，M4 upstream smoke 113；未计为 PASS |
| MISTRUSTED | 6 | 均为 `ref_int8:any` zero-trust 用例，0 个涉及策略/f32 brg_matmul |
| UNIMPLEMENTED | 2 | 与上述 2 个上游 f32 zero-point 拒绝对应的 unimplemented 标志 |
| DOCUMENTED | 4 | 2 个 non-zero offset（上游既有不支持，baseline=candidate 同失败）+ 2 个 zero-point 拒绝对照记录 |

覆盖范围对照用户要求：

- **数值正确性**：独立 FP64 参考、随机、正负混合、强抵消、极值、零值、重复执行、权重变化、容差分析（C01/C02）。
- **形状边界**：M/N/K 阈值±1、二次幂、N/K tail、M_chunks 1/2/3/4/7/8、小矩阵、大工作集、规则/不规则（C01/C04/C10）。
- **布局与属性**：plain、padded stride、transposed、prepacked、runtime dims、batch/3D、offset（已记录限制）、bias、post-ops、scales、zero points（上游拒绝）、decompression、sparse、原有路径回退（C03/C10）。
- **内存安全**：guard page、canary、非对齐合法地址、A/B/C 边界、user scratchpad、输入不变性、ASan 负向控制与正向回归、JIT 未插桩边界（C12/C13）。
- **并发**：独立 primitive、合法共享 primitive、独立 user scratchpad、多线程、P8/E8/ALL24 等线程配置（C05/C14）。
- **性能边界**：正收益目标、Holdout 独立验证、历史严重负收益、原有回退路径、cache 未知回退、线程配置变化、多 M chunk 重复复制（C15/C17/C18/C19/C20）。

## K. 最终正式性能结果

### K.1 测量口径

- 环境：Intel Core i7-14650HX（8 P-core with SMT + 8 E-core，24 logical CPU，30 MB L3，2 MB L2/P-core，4 MB L2/4 E-core），16 GB DDR5，Windows 11 Home 10.0.26300，MSVC 19.44.35228 Release（Debug 用于回归），OpenMP vcomp 2.0，有效 ISA `avx2_vnni`，FP32 实现 `brg_matmul:avx2`。
- 方法：`benchdnn --matmul --mode=P --dt=f32 --stag=ab --wtag=ab --dtag=ab --max-ms-per-prb=100`；每 shape 每进程取 min time；base/candidate 交替顺序（AB/BA）独立进程配对；paired speedup = 每对 `base_min / cand_min` 的比值；报告配对中位数与范围。线程配置用进程级亲和掩码：P8=8 线程/`0x5555`，ALL24=24/`0xFFFFFF`，1t=`0x1`，T2=`0x5`，T4=`0x55`，P16=`0xFFFF`，E8=8/`0xFF0000`，MIX16=16/`0xFF5555`，DEFAULT 无覆盖。
- 不允许运行基准时并发 CPU 重负载；未使用或伪造 PMU/cycles/IPC/cache-miss/DRAM 指标；copy 字节/调用为软件配置模型计数。
- 历史数据：M4 冻结原始数据文件未修改、未删除、未覆盖。M4 B 与最终源码的配置模型在 P8/ALL24 的 184/184 行完全一致；最终源码另有独立定向复测（K.4）。

### K.2 M4 / M5 统计差异统一解释（强制门禁）

| 指标 | M4 报告 | M5 报告 | 最终权威口径 | 解释 |
|---|---:|---:|---:|---|
| P8 目标集 12 shapes 中位数 | 1.572x | — | 1.5715x（1.572x） | M4 “目标集”= `m2_shapes_target.txt` 12 shapes，非 92-shape 全矩阵 |
| ALL24 目标集 12 shapes 中位数 | 1.479x | — | 1.4785x（1.479x） | 同上 |
| Holdout 15 domain shapes 中位数 | P8 1.327x / ALL24 1.130x | — | P8 1.327x / ALL24 1.130x | Holdout 冻结于 2026-12-17T11:59:17Z，早于 Candidate B 设计，未用于调参 |
| 最终回归 92 shapes 全矩阵中位数 | P8 1.131x / ALL24 1.117x | P8 1.1305x / ALL24 1.1165x | P8 1.1305x / ALL24 1.1165x | 相同 92 条原始记录，M4 为三位小数显示/四舍五入；样本数均为 92；M5 重算值精确 |
| P8 ENABLE 行数与门槛 | 52/52 ≥1.058x | 52/52 | 52/52 ≥1.058x（min 1.058x） | 一致；92 行中无任何非 ENABLE 行 ≥1.058x |
| ALL24 ENABLE 行数与门槛 | 47/47 ≥1.094x | 49/49 | **47/47 ≥1.094x（min 1.094x）** | **M5 口径错误**：M5 `recompute.ps1` 统计“全部 92 行中 speedup ≥1.094”的数量=49，误当 ENABLE 数；其中 2 行为非 ENABLE：`48x2048:2048x2368`（FALLBACK，1.120x，5-pair 同路径噪声）与 `1x4096:4096x4096`（OUT_OF_DOMAIN，1.109x）。真实 ENABLE 仍为 47/47，与 M4 一致；数据未新增/删除/重复，只是统计口径错误。 |

其他统计量（统一口径，来自 `final_summary_console.txt` 与 `final_joined_*.csv`）：

- P8 全矩阵 92：中位 1.1305x，geo 1.349x，min 0.900x（`33x65:65x17`，out-of-domain 2 µs 级噪声），max 4.669x；ENABLE n=52 中位 1.496x / geo 1.704x / min 1.058x；FALLBACK n=6 中位 1.001x / min 0.982x；OUT_OF_DOMAIN n=34 中位 1.000x / min 0.900x；非目标列表 n=16 中位 0.999x。
- ALL24 全矩阵 92：中位 1.1165x，geo 1.274x，min 0.909x（`33x65:65x17`），max 3.291x；ENABLE n=47 中位 1.488x / geo 1.602x / min 1.094x；FALLBACK n=11 中位 1.009x / min 0.952x / max 1.120x；OUT_OF_DOMAIN n=34 中位 1.000x / min 0.909x / max 1.109x；非目标列表 n=16 中位 0.999x。
- 集合定义：目标集 12 shapes（`m2_shapes_target.txt`）；M2 验证集 9；M3 验证集 10；Holdout 15 domain + 6 controls + 4 strided；最终回归 92 个 2D 形状（`m4_shapes_regression.txt` 93 行含 1 个 batch-3D 非 ab 标签行，benchdnn 2D ab 矩阵为 92）。M5 报告没有新增/删除/重复记录；raw CSV/logs 完整保留在 `evidence/m4/perf/`。
- 源码差异：M4 B `f5bbea8b63` → 最终源码 `fd6b6179b3` 仅 cache-unknown 回退差异；本机 cache 始终可用，最终源码 184/184 配置与决策一致；最终源码定向复测见 K.4。不将 M4 数据无条件标记为最终源码实测。

### K.3 最终源码版本/数据集合统一总表

| 源码版本 | 数据集合 | 环境/线程 | 样本数量 | 统计方法 | ENABLE / 回退 | 结果 | 最不利结果 |
|---|---|---|---|---:|---|---:|---:|
| `f5bbea8b63`（M4 B；最终配置等价） | 目标集 12 | i7-14650HX / Win11 / MSVC 19.44 / P8 | 5 pairs × 12 | 配对 `base/cand` min-time 比值中位数 | 12 ENABLE / 0 回退 | 中位 1.572x；geo 1.686x | 1.123x |
| 同上 | 目标集 12 | 同上 / ALL24 | 5 pairs × 12 | 同上 | 12 ENABLE / 0 回退 | 中位 1.479x；geo 1.555x | 1.137x |
| 同上 | Holdout 15 domain | 同上 / P8 | 5 pairs × 15 | 同上 | 12 ENABLE / 3 回退 | 中位 1.327x；geo 1.466x；12/15 ≥1.05x | 0.982x（fallback 同路径噪声） |
| 同上 | Holdout 15 domain | 同上 / ALL24 | 5 pairs × 15 | 同上 | 10 ENABLE / 5 回退 | 中位 1.130x；geo 1.229x；10/15 ≥1.05x | 0.954x（fallback 同路径噪声） |
| 同上 | 最终回归 92 | 同上 / P8 | 5 pairs × 92 | 同上 | 52 ENABLE / 6 FALLBACK / 34 OUT_OF_DOMAIN | 中位 1.1305x；geo 1.349x；ENABLE 52/52 ≥1.058x（min 1.058x）；FALLBACK 中位 1.001x | 0.900x（域外小形状噪声）；ENABLE 最差 1.058x |
| 同上 | 最终回归 92 | 同上 / ALL24 | 5 pairs × 92 | 同上 | 47 ENABLE / 11 FALLBACK / 34 OUT_OF_DOMAIN | 中位 1.1165x；geo 1.274x；ENABLE 47/47 ≥1.094x（min 1.094x）；FALLBACK 中位 1.009x | 0.909x（域外小形状噪声）；ENABLE 最差 1.094x |
| 同上 | 历史负样本/边界 7-pair（B7） | 同上 / P8 | 7 pairs × 13 | 同上 | 按形状 | 见 L 节 | `6x3072:3072x2368` 0.922x（fallback 噪声；9p 同路径复核见 M4） |
| 同上 | 历史负样本/边界 7-pair（B7） | 同上 / ALL24 | 7 pairs × 13 | 同上 | 按形状 | 见 L 节 | `20x2056:2056x2368` 0.937x（fallback 同路径噪声，M4 9p 0.971x） |
| `fd6b6179b3`（最终源码） | 定向复测 11 shapes | 同上 / P8 | 5 pairs × 11 | 同上 | 4 ENABLE（含 20x2056x2304）/ 其余回退或域外 | 目标3 中位 1.221x（1.098–2.742x）；回退5 中位 1.016x（0.985–1.061x）；域外2 1.005/1.010x | 回退最低 0.985x |
| `fd6b6179b3`（最终源码） | 定向复测 11 shapes | 同上 / ALL24 | 5 pairs × 11 | 同上 | 3 ENABLE / 其余回退或域外 | 目标3 中位 1.667x（1.446–2.115x）；回退5 中位 1.009x（0.940–1.068x）；域外2 1.000/0.996x | 回退最低 0.940x（5-pair 噪声；单形状 `2x2048x2304` 9-pair 中位 0.964x，范围 0.755–1.159x，同路径） |
| `fd6b6179b3`（最终源码） | 单形状负样本 `2x2048:2048x2304` | 同上 / ALL24 | 9 pairs | 同上 | FALLBACK（配置=基线） | 0.964x（M4 9p 0.995x） | 单对范围 0.755–1.159x |

不同线程配置对关键形状的 paired median（M4 B 5-pair；P8/ALL24 取自最终矩阵，其余取 `summary_m4_final_B_*`）：

| 形状 | 1t | T2 | T4 | P8 | P16 | E8 | MIX16 | ALL24 | DEFAULT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `16x2056:2056x2312`（回退） | 1.050x | 0.996x | 0.994x | 0.996x | 0.968x | 0.969x | 1.024x | 1.026x | 1.034x |
| `2x2048:2048x2304`（回退） | 0.993x | 0.973x | 1.024x | 1.006x | 1.011x | 0.993x | 0.896x（噪声） | 0.959x | 1.001x |
| `32x4096:4096x4104`（ENABLE） | 1.150x | 1.193x | 1.235x | 1.713x | 1.697x | 1.048x | 1.173x | 1.410x | 1.490x |
| `256x4096:4096x4104`（ENABLE, M_chunks>1） | 1.193x | 1.222x | 1.119x | 1.138x | 1.770x | 1.188x | 1.209x | 1.581x | 1.576x |

说明：P8/ALL24 与其它线程配置的 5-pair 数值来自同一批 M4 final B 总结文件；回退形状的 sub-ms 过程噪声在 5-pair 批次中可出现 ±5–12%（U-U 9-pair 中位噪声底 0.972–1.026；MIX16 `2x2048x2304` 0.896x 被 M4 文档记录为 noisy fallback deviation，9-pair 复核与 U-U 检查确认为噪声/同路径）。多 M chunk 重复复制成本被计入 `copy_bytes` 与 `q`，`256x4096x4104` 仍为稳定正收益。

### K.4 最终源码定向复测（M6 新增，`evidence/m6/perf/`）

基于最终源码 Release DLL（SHA256 `308D1B...`）对比干净上游 `v3.14.2` benchdnn（`m4-u-release`，DLL SHA256 `B2A39E81...`，来自 `4db28466`），5 交替 pair，同一 benchdnn 方法：

| shape | 类别 | P8 paired median (range) | ALL24 paired median (range) |
|---|---|---:|---:|
| `32x4096:4096x4104` | 目标 ENABLE | 1.221x (0.945–1.582) | 1.446x (1.369–1.527) |
| `32x4096:4096x3072` | 目标 ENABLE | 2.742x (2.547–2.959) | 2.115x (1.830–2.151) |
| `256x4096:4096x4104` | 目标 ENABLE / M_chunks | 1.098x (1.057–1.139) | 1.667x (1.633–1.815) |
| `2x2048:2048x2304` | 历史负样本 FALLBACK | 1.034x (0.925–1.129) | 0.940x (0.906–1.015)；9-pair 0.964x (0.755–1.159) |
| `6x3072:3072x2368` | 负样本 FALLBACK | 0.985x (0.884–1.053) | 1.068x (0.957–1.160) |
| `16x2056:2056x2312` | 负样本 FALLBACK | 1.016x (0.999–1.033) | 1.023x (0.968–1.079) |
| `20x2056:2056x2368` | 负样本 FALLBACK | 1.061x (0.993–1.077) | 1.009x (0.979–1.086) |
| `20x2056:2056x2304` | P8 ENABLE (q=10) / ALL24 FALLBACK (q=10<16) | 1.327x (1.200–1.375) | 1.029x (0.970–1.219) |
| `12x2304:2304x2560` | Holdout 让步 FALLBACK (q=6) | 0.987x (0.916–1.042) | 0.985x (0.935–1.012) |
| `32x4096:4096x1000` | 域外非目标 | 1.005x (0.927–1.025) | 1.000x (0.938–1.108) |
| `64x2048:2048x2048` | 非目标 2^N 既有路径 | 1.010x (0.966–1.071) | 0.996x (0.958–1.052) |

原始日志与配对 CSV：`docs/project05/evidence/m6/perf/`。该复测用于最终源码一致性与代表性回归检查，不改写 M4 冻结矩阵。

## L. 历史负收益样本的处置

M3 G4/G1 最严重回退在 M4 Candidate B 中通过通用成本条件（cache-resident + q 阈值 + 超订阅加倍）触发回退，恢复上游配置，而非 shape 黑名单：

| 负样本 / 配置 | M2/M3 A（b0a357a2） | M4/M6 B/最终 source | 处置 |
|---|---:|---:|---|
| `2x2048:2048x2304` ALL24 | 0.524x（M3）/ 0.536x（M4 复现） | 0.995x（M4 9-pair）；M6 最终源码 5-pair 0.940x、9-pair 0.964x（同路径噪声） | FALLBACK，配置与上游一致（`span=18.9MB <= L3 31.5MB`, `q=1 < 16`） |
| `2x2048:2048x2304` P8 | 0.821x | 1.006x（M4 B 7-pair/最终矩阵）；M6 5-pair 1.034x | FALLBACK（q=1 < 8） |
| G1 `16x2056:2056x2312` E8 / MIX16 / ALL24 / DEFAULT | 0.849x / 0.839x / 0.953x / 0.950x | 0.969x / 1.024x / 1.026x / 1.034x | FALLBACK，严重回退移除（E8 为同路径噪声，~0.97） |
| G4 `6x3072:3072x2368` ALL24 | 0.878x | 1.002x（M4 9p）；M6 5p 1.068x | FALLBACK |
| G4 `20x2056:2056x2368` ALL24 | 0.950x | 0.971x（M4 9p）；M6 5p 1.009x | FALLBACK（`q≈5`） |
| `20x2056:2056x2304` ALL24 | 1.141x（A 正收益） | 0.952x（5p 噪声，9p 0.989x）；M6 1.029x | FALLBACK，有意牺牲正收益换稳健性 |
| `12x2304:2304x2560` P8（Holdout） | 1.621x（A） | 1.017x（M4 B 5p）；M6 0.987x | FALLBACK（q=6 < 8），有意牺牲 |
| `48x2048:2048x2368` ALL24（Holdout） | 0.959x（A 负收益） | 1.120x（5p fallback 噪声）；配置=上游 | FALLBACK，移除负收益 |
| `96x2304:2304x2528` ALL24（Holdout） | 1.148x（A） | 1.003x | FALLBACK（牺牲小幅正收益） |
| `6x3072:3072x2368` P8 | 1.173x（A） | ~0.985x | FALLBACK，有意牺牲 |
| `16x2056:2056x2312` P8 / P16 / T2 | 1.097x / 1.492x / 1.182x（A） | 0.996x / 0.968x / 0.996x | FALLBACK，有意牺牲 |
| Strided holdout `48x...` P8 | — | 5p 0.948x；9p 0.997x（U-U 1.003x） | 噪声确认，非回归 |
| 非目标 `32x4096:4096x1000` P8 | — | 5p 批次 0.917x；9p 0.999x | 噪声确认，非回归 |

结论：当前策略下不存在 0.5x/0.8x 级严重回退；最终矩阵中所有 ENABLE 行均为正收益（P8 ≥1.058x，ALL24 ≥1.094x）；剩余 <1.0 中位数均为回退/域外同路径的 sub-ms 测量噪声或已明确接受的 Holdout/小 M 让步；历史负样本原始数据保留在 `evidence/m3`、`evidence/m4`，M6 最终源码复测保留在 `evidence/m6/perf`。

## M. 独立验证与泛化边界

- Holdout 15 domain 形状在 Candidate B 设计前冻结（`FREEZE_MANIFEST.md`，含 sha256 清单），从未用于阈值选择；结果：P8 中位 1.327x（12/15 ≥1.05x，0/15 ≤0.95x，最差 0.982x）；ALL24 中位 1.130x（10/15 ≥1.05x，0/15 ≤0.95x，最差 0.954x）。A 的 3 个 Holdout 负样本（3x P8 0.923x、9x ALL24 0.890x、48x ALL24 0.959x）在 B 中被移除；部分小 M 正收益被有意牺牲（如 `12x2304:2304x2560` P8 1.621x→~1.0）。
- Holdout 非目标对照 6 例与 strided 4 例：无策略路径改变；唯一 wide-range `96x2304:2304x2528` stride B=2560 ALL24（5-pair 0.84–1.44，fallback 1.197x）标记为 inconclusive noise，未据此调参。
- 泛化边界：仅单台 i7-14650HX、Windows/MSVC/OpenMP vcomp 2.0；无第二台 AVX2 硬件、无 Linux/GCC/Clang/UBSan/TSan/TBB；跨平台模板 `scripts/project05/run_m4_cross_platform_template.sh` 未执行。因此不声称所有 AVX2 CPU 获得相同收益；阈值在其他微架构/缓存/线程环境可能需要重新验证。

## N. 源码终审及需求追溯

- 自主核心源码终审：100% 审查 `brgemm_matmul_utils.cpp` 修改（M5 审计 + M6 复核）；最终 diff 仍只有该文件 +172/-0；无 API/ABI/JIT/Xbyak/blocking/测试改动；无临时实验开关；无 benchmark 特判。
- 账本：`docs/project05/audit/SOURCE_AUDIT_LEDGER.json`（已更新为 M6 最终状态，含最终核心源码统计、工具/脚本/文档清单与结论）。
- 需求追溯：`docs/project05/audit/REQUIREMENTS_TRACEABILITY.json`（M0–M6 需求逐条映射；M6 交付需求补全为已验证；修正 M4 ENABLE 计数说明与 R2-01 行数为最终 +172/-0）。
- 验收摘要：`docs/project05/audit/FINAL_ACCEPTANCE_SUMMARY.json`（含最终版本、统一性能、测试汇总、缺陷登记、GitHub/Tag/CI 状态）。
- 历史 M0–M5 报告保留为工程过程证据；最终口径以本报告与上述 JSON 为准。

## O. 工程构建与可复现 Demo

构建命令（仓库根目录；不依赖绝对路径）：

```powershell
cmake -S . -B build/win-release -G "Visual Studio 17 2022" -A x64 `
  -DCMAKE_BUILD_TYPE=Release -DONEDNN_BUILD_TESTS=ON -DONEDNN_BUILD_EXAMPLES=OFF `
  -DONEDNN_GPU_RUNTIME=NONE -DONEDNN_CPU_RUNTIME=OMP -DONEDNN_LIBRARY_TYPE=SHARED
cmake --build build/win-release --config Release
```

Debug：相同命令使用 `build/win-debug` 与 `CMAKE_BUILD_TYPE=Debug`、`--config Debug`。

Demo 文件：

- 程序：`tools/project05/demo/demo.cpp` + `CMakeLists.txt`（CMake 自动定位仓库根，不硬编码 D 盘路径）；
- 脚本：`scripts/project05/run_demo.ps1`（自动构建 Demo、构建/复用干净基线、调用实际增强 oneDNN，不依赖未提交临时文件）；
- 运行：`powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project05\run_demo.ps1 -OutDir build\demo-evidence`；可传 `-BaselineDll` 指定已构建干净基线 DLL，或让脚本从固定上游 commit 自动构建；
- M6 实际运行证据：`docs/project05/evidence/m6/demo/demo_results.txt` 与 `demo_run_console.log`。

M6 Demo 实测摘要（单次演示，非正式基准；P8 8 线程/`0x5555`）：

- 环境：`Intel(R) Core(TM) i7-14650HX`，24 逻辑 CPU，ISA `avx2_vnni`，oneDNN 版本打印 `3.14.1`（上游 v3.14.2 Tag 的 CMake 版本细节），实际实现 `brg_matmul:avx2`；
- 目标 `32x4096:4096x4104`：baseline scratchpad=5,248 B，optimized scratchpad=2,102,528 B，policy=ENABLED（`LDB=64, use_buffer_b=1`），min 3.7885 ms → 2.3769 ms（1.594x 单次），FP64 correctness PASS，repeat_bitwise=1，inputs_unchanged=1，max_tol_ratio=7.6e-5；
- 历史负样本 `2x2048:2048x2304`：baseline/optimized scratchpad 均为 5,248 B，policy=FALLBACK（`reason=cache_resident_low_compute`, q=1.000, min_q=8.0, l3_bytes=31,457,280, span_bytes=18,874,368），FP64 correctness PASS；单次 min 0.1012→0.0805 ms（1.257x，仅为单次演示噪声，同路径配置一致）；
- 非目标 `64x2048:2048x2048`：两边 scratchpad 均 2,102,528 B（上游既有 2^N copy 路径），policy=NOT_APPLICABLE，FP64 correctness PASS，单次 1.062x；
- `DEMO_STATUS=PASS`。

## P. 已接受的产品、工具链及硬件限制

- 单机证据：仅 Intel Core i7-14650HX（Windows 11 Home 10.0.26300, 16 GB DDR5, 8 P-core SMT + 8 E-core, 30 MB L3），有效 ISA `avx2_vnni`（AVX2 + AVX-VNNI；无 AVX-512/AMX）；FP32 MatMul 派发 `brg_matmul:avx2`，VNNI 不用于 FP32 compute。
- 工具链：VS 2022 17.14.37 / MSVC 19.44.35228 / Windows SDK 10.0.26100.0 / CMake 4.4.2 / Ninja 1.13.2 / Git 2.55.0；无 Linux 发行版（WSL2 无 distro）、无 GCC/Clang/objdump/readelf/perf/可用 Python；无 TBB/UBSan/TSan。
- 无硬件 PMU/ETW/xperf 权限；所有 Cache/DRAM/IPC 解释为基于软件计数/配置/计时与源码的机制推断，不是硬件计数器证明。
- `get_per_core_cache_size(3)=1,310,720` B/core，`hardware_concurrency()=24` → `l3_bytes=31,457,280` B；该 L3 估计使用逻辑 CPU 总数而非进程亲和掩码，在 P8/P16 绑定下会高估本进程可用 L3 份额（已记录，不改策略）。
- `get_num_cores()=12` 在混合核 CPU 上为物理核近似代理，仅用于 `nthr > num_cores` 的超订阅阈值（8→16）。
- 阈值与策略参数是经验值，不保证其他 AVX2 CPU/线程运行时最优；无跨硬件性能声明。
- sub-ms 形状存在进程/调度/地址布局噪声（U-U 9-pair 中位 0.972–1.026；单对比值尾部可达 ±20%）；fallback 同路径 5-pair 批次可出现 ±5–12% 表观差异，已通过单形状 9-pair 与 U-U 复核区分。
- 复制路径成本：每线程 256 KiB buffer（总 scratchpad `nthr*262,784+256` B；ALL24 6.3 MB）；复制 kernel JIT 增加缓存创建约 4–6 µs，冷创建约 0.38–0.47 ms；一次性小任务不摊销。
- 上游既有不支持项（非本项目引入）：non-zero submemory offset（`test_gemm_f32` 2 skip；候选与基线同为失败，策略通过 `zero_offset` 排除）；f32 zero points 被上游拒绝；AVX2 packed sparse/dropout 等 SKIP；这些不被当作 PASS。
- ASan 覆盖 C++ 宿主代码，不插桩 JIT 机器码，不是竞争检测器；guard-page/canary 覆盖测试端点/尾块/多线程/用户 scratchpad 边界，但不构成对所有可能指令地址组合的形式证明。
- Build 目录 verbose version stamp 反映 CMake 配置时 HEAD（例如 oneDNN verbose 显示 `v3.14.1 (commit 4db28466...)`），源码提交、binary SHA256、配置模型与日志为权威 provenance。
- P3 观察项 P3-02：opt-in verbose 在 cache-unknown 保守回退中复用 `reason=cache_resident_low_compute` 标签；`l3_bytes=0` 与 `min_flops_per_copy_byte=0.0` 可区分；仅诊断文案，不影响行为。为保持源码冻结未修改。
- 跨平台 POSIX 模板未执行，不作为已验证证据。CI：未运行（NOT RUN）；没有将上游其他 commit 的 CI 结果作为本项目结果。

## Q. 最终 Git 提交及版本信息

- 上游基线：`v3.14.2` / `4db284662a37cf46401655b5ee99391d9de52c00`（完整历史与 Tag 保留）。
- 最终业务源码提交（核心源文件最后一次变更）：`fd6b6179b3ee2210dae53923f2f4c73b37d9fd5b`（`brgemm_matmul_utils.cpp` +172/-0；blob `d65474fdb399c11b5ba15a4f545b301ddf11dc70`）。
- M4 Candidate B 核心提交：`f5bbea8b63fac3cc7512b785fde489a1b649a205`；M2 核心提交：`b0a357a25dddba1986ab241477d6f8293cd1a7f3`。
- M6 交付内容提交：`b0bf5ace454db9bb1fbd3a7e4ab83f98e17e9341`（`docs: finalize Project 05 delivery and validation evidence`，已推送个人 origin 并核验远端分支 SHA 一致；默认分支 `project05/main` 经 `git ls-remote --symref origin HEAD` 验证）。
- M6 最终封板提交：正式 annotated Tag `project05-v1.0.0` 指向的最终封板提交（在内容提交之后记录内容 SHA 与远端核验信息；Tag 信息由本地/远端 `git rev-parse project05-v1.0.0^{commit}` / `git ls-remote` 核验，远端分支与 Tag 与本地一致）。
- Remotes：
  - `origin` = `git@github.com:wangwangscodeheart/oneDNN-CPU-Performance-Engineering.git`（M6 推送 `project05/main` 与 `project05-v1.0.0`；未 force push）
  - `upstream` = `https://github.com/uxlfoundation/oneDNN.git`（未修改、未推送）
- 仓库治理：未提交 build 产物、PDB/EXE/DLL、.idea、临时 worktree、诊断二进制、Token/私钥或本机敏感信息；仅提交源码、正式报告、账本、测试脚本、探针与必要原始证据；`.idea/` 保持 untracked。`LICENSE`、NOTICE、贡献者历史与上游 README 完整保留（根 README 顶部新增 PROJECT 05 入口链接）。
- 检查：`git diff --check` clean；最终 JSON UTF-8 无 BOM 可解析；Markdown 相对链接与脚本路径检查通过；最终 Release/Debug 重建与关键回归通过；Demo 实际运行通过；远端 SHA 与本地一致。
- CI 实际状态：**NOT RUN**（本机无 GitHub API/gh 凭据核验 Actions；本地无 CI 执行记录；未引用上游 CI 结果作为本项目验证）。

## 结论

**FINAL RELEASE PASS — PROJECT 05 SEALED**

项目在固定 oneDNN v3.14.2 基线上完成单一核心源文件的最小成本感知执行策略增强（最终 +172/-0），在冻结 92-shape 矩阵与独立 Holdout 上取得可复现正收益，移除了历史严重回退并保留原有回退路径；正确性、边界、内存安全、并发与上游回归证据完整；M4/M5 统计口径差异已解释并更正；无未关闭的 P0/P1/P2；Demo 可运行；仓库治理、个人 origin 推送与 annotated Tag 已完成。

上述结论不代表整个 oneDNN 已被证明无缺陷，也不代表所有 AVX2 CPU 均可获得相同性能收益。
