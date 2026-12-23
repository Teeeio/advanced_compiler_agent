![TileLang · Ascend 950PR](docs/assets/tilelang.svg)

# TileLang 算子迁移与性能优化

面向 **Ascend 950PR（9579）** 的 75 个 TileOPs 算子。这里维护 GPU 参考、昇腾实现、算子 Agent，以及每次优化对应的用例、测量和复验记录。

**[查看 75 个算子的性能差距](reports/README.md)**　·　[未达标与豁免原因](reports/gaps.md)　·　[提交优化](CONTRIBUTING.md)　·　[Agent 规则](AGENTS.md)

**[申请独立复验](scripts/verification/README.md)**　·　[Add、RMSNorm、MinP 两轮实测](reports/verification/910b2c-pilot/README.md)　·　[台账与复验队列](scripts/verification/ledger/README.md)

**[910B2C 双种子复验与失败分析](reports/verification/910b2c-study/README.md)**　·　[75 个交付包的迁移清单](reports/verification/910b2c-study/migration.md)

[RMSNorm 经验自动发布与独立迁移](reports/verification/910b2c-study/rms-experience/README.md)中，四个来源用例验证通过后形成两组策略。两个留出任务按精度检索并复验，16384 列的 FP16 和 BF16 相对原 512 列分块实现分别降低 69.27% 和 68.85% 耗时。

910B2C 上，75 个算子的 [790 个不同用例](reports/verification/910b2c-study/cases.csv)均通过最近一次双种子复验，其中 50 例使用纯 TileLang，55 例使用混合实现，685 例为框架对照。950PR 验收需在目标设备上重新编译、核对精度和测量性能。

[105 个 TileLang 及混合用例的第二轮实测](reports/verification/910b2c-study/repeat-audit/comparison.md)均通过计时后的第三种子校验。46 例连续保留同一候选，54 例连续保留基线，5 例选型改变。

[验证 Agent 升级前后实测](reports/verification/910b2c-study/agent-ab/README.md)中，同卡 Add 预设异常拦截从 1/4 提至 4/4，整次复验中位耗时增加 21.9%。重放同一批 105 份真实回执，两版选型全部一致。

## 交付进度

<!-- INVENTORY_START -->

| 交付包 | 申报直接达标 | 申报豁免 | 申报未达标 |
| ---: | ---: | ---: | ---: |
| **75** | 7 | 32 | 36 |

<!-- INVENTORY_END -->

统计来自各算子 `MANIFEST.yaml` 的原始申报。总表逐项列出 MFU、分类线、差值和最新可用的归档记录。正式验收还需核对逐例正确性、GPU 精度对照与计时条件。

## 第一次接手

| 我要做什么 | 从这里开始 |
|---|---|
| 研究一个算子 | 在[总表](reports/README.md)按负责人或性能差距筛选，打开[算子目录](operators/)核对内核、测试和原始数据。 |
| 复现性能 | 按[复现指南](docs/reproduce.md)检查环境、用例和计时协议，再对照[验收标准](docs/acceptance/)。 |
| 交给 Agent 优化 | 填写[单算子任务卡](docs/guides/agent-task.md)，提交新实验前按[评审清单](docs/guides/review.md)自检。 |
| 调整框架 | 从[主控流程](tilelang-mlir-ascend-950/.opencode/agents/tilelang-op-conductor.md)进入[场景](tilelang-mlir-ascend-950/.opencode/agents/conductor-scenarios/)、[技能](tilelang-mlir-ascend-950/.agents/skills/)和[硬件配置](tilelang-mlir-ascend-950/.agents/platforms/hardware/)。 |

## 一份完整的优化提交

[MinPMaskFwdOp 示例 PR #1](https://github.com/Teeeio/advanced_compiler_agent/pull/1) · [原始交付包](operators/MinPMaskFwdOp/) · [复算命令](CONTRIBUTING.md)

同卡两版的 240 条历史样本中，8 个用例均有加速。各例中位耗时之和从 **620.141 µs** 降至 **169.669 µs**，整体加速 **3.655×**。候选 MFU 为 **4.932%**，距 90% 仍差 **85.068 个百分点**。GPU–NPU 独立精度尚未验证，经验待复验。

## 本地检查

在仓库根目录使用 Python 3.10+。下列检查无需 NPU 或模型服务。

```bash
python -m pip install PyYAML
python scripts/validation/check_manifest.py MinPMaskFwdOp
python scripts/validation/generate_index.py --check
python scripts/test_submission.py
```

## 代码与资料

| 目录 | 内容 |
|---|---|
| [operators](operators/) · [reports](reports/) | 按算子组织的交付包、实验和可追溯的验收记录 |
| [TileOPs](TileOPs/) · [TileOPs-ascend950](TileOPs-ascend950/) | GPU 参考实现和昇腾后端 |
| [tilelang-mlir-ascend-950](tilelang-mlir-ascend-950/) | TileLang 编译环境与 Agent 工作流 |
| [scripts](scripts/) · [templates](templates/) | 环境配置、验收工具和结构化实验模板 |
| [docs](docs/) · [knowledge](knowledge/) | 项目指南、验收标准和经验记录 |
| [environment](environment/) · [archive](archive/) | 工具链快照、配套安装包、早期迁移资料和历史镜像 |

本仓派生自 [xiaolv-667/advanced_compiler_agent](https://github.com/xiaolv-667/advanced_compiler_agent)。`team` 用于协作，`main` 保留上游基线。[旧路径对照](archive/README.md)可用于定位旧报告中的引用。
