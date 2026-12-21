# Ascend 910B2C 双种子复验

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

主要差异在加入 NPU softmax 后出现。仍有 8 组在首行以外产生差异，仅改 p=1 不能解决。计时前的种子 75 在 9 个用例上均失败，未发布 TopP 耗时或方法。下一步先用单行 FP32 用例 `llama-8b-b1-fp32` 比较概率、边界前缀及掩码，再验证多行并列组。不得将 CPU 预计算的子步骤当成 NPU 整算子的性能。

## 复核与入库

设备为 Ascend 910B2C，x86_64，Python 3.11.15，torch 2.10.0+cpu，torch_npu 2.10.0，TileLang 0.1.4，CANN 9.0.0。按[试验协议](../../../scripts/verification/study/README.md)用种子 75 筛选，193 复验。预热 3 次，NPU Event 计时，ABBA 三轮。只有筛选中位数更低且复验 6 对耗时全低才保留候选。Profiler 另行采集。

控制端从两轮发布 59 条测量事实，含 16 条保留基线的记录。跨形状的 5 条方法按适用用例展开为 13 个索引，涵盖等形 Add 的 3 个精度和预填充 RMSNorm 的 2 个精度。用台账快照按 68 个用例分别查询两个设备，910B2C 能查到上述证据，950PR 查询均为空。检索命中不能证明新 Agent 已采纳方法。

在仓库根目录使用受控的原始回执和对应的台账快照重放。两个批次分别运行，输出到不同目录。

```bash
python scripts/verification/study/report.py --raw "$RECEIPT" --snapshot "$SNAPSHOT" --output "$OUT"
python scripts/verification/study/inventory.py --check
```

公开 CSV 提供三次筛选样本、两版各六次复验样本及实现摘要。重放会比对任务、提交、已部署实现的摘要、CPU 结果、选择和已发布事实。私有回执、台账快照和任务券留在受控环境。
