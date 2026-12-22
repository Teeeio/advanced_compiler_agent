# Ascend 910B2C 双种子复验

## 截至 PR #14 的最近结果

24 个算子的 205 个用例有双种子记录。每个算子与用例只取最近一次完成的试验。199 例通过 CPU 对照和设备计时，118 例保留候选、81 例保留基线。有效结果中 35 例为纯 TileLang、21 例为混合实现、143 例为框架对照。其余 6 例在新内核的正确性初筛失败，旧版有效记录仍可追溯。比较基线随批次改变，不能累计相乘或视作 950PR 达标。

[804 行对照表](cases.csv) 将历史 950PR 主计时、MFU 与 MBU、MFU 差距和最近一次 910 复验并列。按历史 MFU 严格大于目标统计，19 例过线、653 例未过线、132 例缺值。后者包括 108 例缺主计时、15 例按延迟判定、7 例 FLOPs 为零、2 例未报 MFU。599 例尚未进行 910 双种子复验，51 个算子尚无双种子记录。

| 批次 | 实测证据 | 结果 |
|---|---|---|
| #10 | [44 项复验](sweep/summary.md) · [样本](sweep/cases.csv) | 9 个 TopP 在两个种子上逐位一致。新增 SSDChunkCumsum、Hadamard、MergeAttentionStates、TopK。 |
| #11 | [60 项复验](native/summary.md) · [样本](native/cases.csv) | Amax 的 5 例纯 TileLang 中 1 例保留新分块。TopP 的 9 例均采用混合实现。新增 6 个算子的框架对照。 |
| #12 | [22 项复验](hybrid/summary.md) · [样本](hybrid/cases.csv) | RMSNorm 5 例中 2 例保留新分块，MinP 8 例均保留原方案。新增 SSDStatePassing 和 SSDChunkCoupling。 |
| #14 | [80 项复验](portability/summary.md) · [样本](portability/cases.csv) | 74 例完成，27 例保留候选。纯 TileLang 的 RMSNorm 有 15/16 例保留新分块，MHCPost 两例保留基线。KV 和 MoE 增加 56 个用例。 |

**SSDStatePassing** 的纯 TileLang 实现有 6 例在初筛失败。用有初态的 `1p3b-init-fp16` 复现，前两步均在容差内，第三步的最大绝对误差为 0.2803。从输出反推，衰减系数重复使用首项 0.97364，原第二项约为 0.77216。保留 #14 原样，另用一维 UB 索引和线性地址复测，沿用原输入与容差。

**TopP** 的 CPU 参考与逐位比较保持不变。#10 在 NPU 上对齐单精度指数和分道累加，代价是大量串行操作。#11 只将 16 路累加移至 TileLang。相对同批逐步累加的框架实现，9 例加速比的中位数为 16.10 倍。单行 FP32 的任务数从 8121 降到 107。只有 FP16、BF16 满足跨用例策略准入，FP32 仍为单例证据。

**Add** 的 6 次等形复验由已发布的 4096 分块策略触发。3 个 FFN 用例采用 8192，耗时下降约 11%。3 个预填充用例保留 4096。不把本次对比归因为知识库的独立收益。

**RMSNorm 和 MinP** 的混合实现都包含框架开销。RMSNorm 在 70B 的 FP16 和 BF16 预填充上，512 列相对 256 列分别缩短 8.47% 和 8.53%。本批没有直接对比原生融合。MinP 的 8 个候选全部更慢，建议下次检查归约、合并和写掩码能否一起完成。

**检索** 覆盖 205 个用例。按设备、算子及用例检索，910B2C 有 262 条测量记录（含最初 3 条试点及多次复验）和 21 个策略索引，对应 7 组独立策略。950PR 对这批证据的命中为 0。历史策略只给出优先复测建议。

## 75 个交付包的准备情况

- [本地 CPU 参考](cpu-reference.csv) 运行 62 项，[大内存补测](cpu-large.csv) 覆盖其余 11 个原先因内存跳过的用例。合计 73 个算子各取一个原始工作负载，68 项来自昇腾清单，5 项来自通用清单。DeltaNetFwdOp、GLAFwdOp 依赖 FLA，尚无独立 CPU 输出。这里只验证参考能生成输出。
- Hadamard 只取 `base_order=1` 的蝶形分支，隔离未使用的算子导入。FusedMoESharedExpert 的最小用例没有共享权重，按[原参考](../../../TileOPs-ascend950/workloads/moe.py#L978)只返回路由结果，不能证明共享专家路径正确。
- [SDK 差异](sdk.csv) 用方舟实机的公开符号表对照交付源码。74 个包引用该镜像缺少的 `tilelang.ascend.language`。其余 1 包为间接引用，无法凭静态扫描判定能否运行。
- [108 条主计时空值](history-audit.md) 均已逐条核对。缺少可对齐的证据，未回填。后续处理见[迁移清单](migration.md)。

### 复现 CPU 检查

在受信任的仓库副本用 Python 3.12、PyTorch、PyYAML 和 einops 0.8.2 运行 `python scripts/verification/study/reference_smoke.py`。Linux 大内存主机用同一脚本追加 `--large`，按第一次输出的跳过项逐进程执行，核对用例和全部输入规格。首批用 PyTorch 2.6.0 单线程，方舟补测用 2.10.0、8 线程、64 GiB 主机内存。补测 CSV 中的秒数含进程启动、造数和参考计算，峰值是进程最大常驻内存，均非设备计时。

方舟为 Python 3.11.15。通用清单的两个 MLA 反向用例首次因 Python 3.12 的泛型语法无法加载。仅在临时副本中移除 [forward_arguments](../../../TileOPs/src/tileops/manifest/_signature.py#L233) 函数名后的 `[T]`，保留延迟求值的类型注解和原始计算。补测文件依次汇合首次完成的 3 项、昇腾清单剩余 6 项及通用清单 2 项。原始交付和清单未改动。

## 首轮及第一次补测的历史结果

[首轮 68 例](first/summary.md) · [首轮样本](first/cases.csv) · [补测 12 例](recheck/summary.md) · [补测样本](recheck/cases.csv) · [75 个交付包迁移清单](migration.md)

在模力方舟单张 910B2C 上，5 个算子的 68 个不同用例有 59 个通过正确性和计时检查。43 个保留新候选，16 个保留基线，9 个 TopP 的掩码仍与 CPU 不一致。每个用例只计最近一次已完成的双种子复验。[首轮 PR #7](https://github.com/Teeeio/advanced_compiler_agent/pull/7) 的失败记录仍可查，[PR #8](https://github.com/Teeeio/advanced_compiler_agent/pull/8) 仅补测这 12 个用例。

| 实现及范围 | 用例 | 保留候选 | 保留基线 | 失败 |
|---|---:|---:|---:|---:|
| Add · TileLang 分块 | 9 | 7 | 2 | 0 |
| Add · PyTorch 通道广播 | 3 | 1 | 2 | 0 |
| RMSNorm · 原生融合与分步计算 | 34 | 34 | 0 | 0 |
| Amax · 框架归约 | 5 | 0 | 5 | 0 |
| MinP · 掩码写入 | 8 | 1 | 7 | 0 |
| TopP · 全词表排序和掩码 | 9 | 0 | 0 | 9 |

本次用独立的 910B2C 试验实现比较候选。仅表中第一行执行 TileLang。其余 59 例是框架对照。原 950PR 交付内核、GPU 精度、正式 MFU、MBU 和验收结论均未更新。其余 70 个算子已盘点，未在本批运行。

75 个交付包均通过清单和目录结构检查。其中 [FusedMoESharedExpertFwdOp](../../../operators/FusedMoESharedExpertFwdOp/MANIFEST.yaml) 与 [KDAFwdOp](../../../operators/KDAFwdOp/MANIFEST.yaml) 记录的正确性用例数为 0。前者还同时标记通过，需补齐原始证据再判断。

## 哪些结果值得复测

- **等形 Add**。两个形状、三种精度均选 4096 元素分块。相对各自 2048 元素基线，复验加速 1.763–1.897 倍。广播偏置只有 BF16 通过持续加速条件。FP16 和 FP32 虽然候选中位数略低，仍保留基线。
- **BF16 Add**。首轮直接相加未通过编译。补测在 UB 中升至 FP32 相加，再舍入至 BF16，3 例均严格匹配 CPU。预填充从 165.907 降到 94.118 µs。两版都做同样的类型转换，此处收益比较的是分块大小，不能据此推断类型转换更快。
- **RMSNorm**。34 个用例中，原生融合相对分步实现的逐例加速比中位数为 4.623 倍。6 个超大形状两版都分 4 块，计入拼接。可用作后续 TileLang 性能对照。
- **Amax 与 MinP**。Amax 全部保留基线。MinP 仅 `llama-8b-b256-float16` 选择 `where`，413.241 降到 396.035 µs，不推广到其他形状。

## TopP 差异定位

[诊断脚本](../../../scripts/verification/study/diagnose_topp.py) · [两种子逐例掩码差异](recheck/topp-diagnostic.csv) · [仓库端点定义](../../../TileOPs-ascend950/src/tileops/ops/sampling/top_p_mask.py)

对每个输入逐步将计算移到 NPU，保持原 CPU 参考、输入和逐位检查。表中统计至少有一个掩码差异的输入组。诊断 CSV 从方舟终端的独立输出逐行转录，不参与计时、准入或复验结论。

| 移到 NPU 的计算 | 有差异 / 共 18 组 | 位置差异总数 |
|---|---:|---:|
| 只求阈值和写掩码，使用 CPU 概率、排序和前缀。分别试 amin 和 gather | 各 0 | 各 0 |
| 再加入 cumsum | 1 | 2 |
| 再加入排序 | 1 | 2 |
| 再加入 softmax，即首轮完整路径 | 12 | 363 |
| 完整路径单独处理 p=1 端点 | 12 | 361 |

主要差异在加入 NPU softmax 后出现。仍有 8 组在首行以外产生差异，仅改 p=1 不能解决。#7 和 #8 在计时前的种子 75 上均有 9 个失败，未发布 TopP 耗时或方法。后续修正见上方 #10、#11。不得将 CPU 预计算的子步骤当成 NPU 整算子的性能。

## 复核与入库

设备为 Ascend 910B2C，x86_64，Python 3.11.15，torch 2.10.0+cpu，torch_npu 2.10.0，TileLang 0.1.4，CANN 9.0.0。按[试验协议](../../../scripts/verification/study/README.md)用种子 75 筛选，193 复验。预热 3 次，NPU Event 计时，ABBA 三轮。只有筛选中位数更低且复验 6 对耗时全低才保留候选。Profiler 另行采集。

控制端从两轮发布 59 条测量事实，含 16 条保留基线的记录。跨形状的 5 条方法按适用用例展开为 13 个索引，涵盖等形 Add 的 3 个精度和预填充 RMSNorm 的 2 个精度。用台账快照按 68 个用例分别查询两个设备，910B2C 能查到上述证据，950PR 查询均为空。检索命中不能证明新 Agent 已采纳方法。

在仓库根目录使用受控的原始回执和对应的台账快照重放。两个批次分别运行，输出到不同目录。

```bash
python scripts/verification/study/report.py --raw "$RECEIPT" --snapshot "$SNAPSHOT" --output "$OUT"
python scripts/verification/study/inventory.py --check
```

公开 CSV 提供三次筛选样本、两版各六次复验样本及实现摘要。重放会比对任务、提交、已部署实现的摘要、CPU 结果、选择和已发布事实。私有回执、台账快照和任务券留在受控环境。
