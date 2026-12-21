![TileLang 算子工程 · Ascend 950PR](docs/assets/tilelang.svg)

# TileLang 算子迁移与性能优化

将 [TileOPs](TileOPs/) 的大模型算子迁移到 **Ascend 950PR（9579）**。仓库包含 GPU 参考实现、TileLang 算子 Agent、昇腾内核和按算子归档的测试证据。

[算子总表](01-验收总览/验收总表.md) · [未达标与豁免清单](01-验收总览/不达标汇总.md) · [复现指南](docs/reproduce.md) · [提交指南](CONTRIBUTING.md) · [Agent 规范](AGENTS.md)

## 交付进度

<!-- INVENTORY_START -->

| 交付包 | 申报直接达标 | 申报豁免 | 申报未达标 |
| ---: | ---: | ---: | ---: |
| **75** | 7 | 32 | 36 |

<!-- INVENTORY_END -->

数字来自各算子的 `MANIFEST.yaml`，表示提交者的申报情况。正式验收还需审核原始用例、GPU 精度对照与真机计时。总表保留申报结论，另列 MFU 距离分类线的差值。

## Agent 提交示例

**[MinPMaskFwdOp 优化对比](https://github.com/Teeeio/advanced_compiler_agent/blob/feat/op-MinPMaskFwdOp-replay/03-算子交付/MinPMaskFwdOp/experiments/20261210-minp-replay/report.md)** · [五份提交文件](https://github.com/Teeeio/advanced_compiler_agent/tree/feat/op-MinPMaskFwdOp-replay/03-算子交付/MinPMaskFwdOp/experiments/20261210-minp-replay) · [离线复算方法](CONTRIBUTING.md)

同卡两版的 240 个历史样本显示，8 个用例的中位耗时之和从 **620.141 µs** 降至 **169.669 µs**，整体加速 **3.655×**。候选 MFU 为 **4.932%**，距离 90% 仍差 **85.068 个百分点**。GPU–NPU 精度尚未对照，经验待复验。

## 阅读历史结论

**如何看一条记录**　以 [DSADenseFwdOp](03-算子交付/DSADenseFwdOp/) 为例，[清单](03-算子交付/DSADenseFwdOp/MANIFEST.yaml)填报直接达标，但 17 个用例中，连续计时只有 11 例超过 50% MFU，事件计时只有 8 例。查看[逐例数据](03-算子交付/DSADenseFwdOp/perf/perf.json)和[验收报告](03-算子交付/DSADenseFwdOp/验收报告.md)才能判断剩余工作。

## 从这里开始

| 任务 | 第一步 | 接下来 |
|---|---|---|
| 接手一个算子 | 在[总表](01-验收总览/验收总表.md)查负责人、差距和报告 | 对照 [GPU 用例](TileOPs/src/tileops/manifest/spec/)与[昇腾实现](TileOPs-ascend950/src/tileops/kernels/ascend/) |
| 调试 Agent | 阅读[主控流程](tilelang-mlir-ascend-950/.opencode/agents/tilelang-op-conductor.md) | 查看[场景](tilelang-mlir-ascend-950/.opencode/agents/conductor-scenarios/)、[技能](tilelang-mlir-ascend-950/.agents/skills/)和[硬件配置](tilelang-mlir-ascend-950/.agents/platforms/hardware/) |
| 验证结果 | 核对[正确性](02-验收口径/正确性标准.md)、[精度](02-验收口径/精度标准.md)和[性能](02-验收口径/性能标准.md) | 找到[逐算子交付包](03-算子交付/)和[按日期保存的结果](05-结果留痕/) |
| 提交一次改进 | 选择[贡献类型](CONTRIBUTING.md)，或使用 [Agent 任务模板](06-交付说明/组员Agent提示词模板.md) | 检查变更范围与证据，按 [PR 模板](.github/PULL_REQUEST_TEMPLATE.md)交接 |

## 本地检查 · 无需 NPU

在仓库根目录使用 Python 3.10+ 和 PyYAML。下列命令只读取交付包和文档，不会安装驱动、启动 Agent 或占用设备。

```bash
git clone -b team https://github.com/Teeeio/advanced_compiler_agent.git
cd advanced_compiler_agent
python -m pip install PyYAML
python 04-一键验收/check_manifest.py DSADenseFwdOp
python 04-一键验收/generate_report.py --check
```

第一项检查示例算子的清单结构，第二项核对全仓索引是否与清单同步。运行内核前请先读[环境、卡位与采样说明](docs/reproduce.md)。

## 从实现到验收

1. **确定范围**　以原始用例的形状、数据类型、输入和参考实现为准，记录清单版本。遇到接口或用例差异，逐项说明。
2. **生成与调优**　[Agent 框架](tilelang-mlir-ascend-950/)按硬件和工具链选择模板。910B 的 NPUIR 实验与 950PR 的 Ascend 实验分开保存。
3. **验证与交付**　核对实际加载的内核，保存逐例正确性、精度、性能和失败原因。依据[性能定义](02-验收口径/MFU口径.md)审查直接达标或豁免材料。
4. **沉淀经验**　[团队经验汇总](团队算子优化经验-总汇.md)供检索。新经验先带上适用条件和复测记录，未经目标平台复验的结论保留为候选。

---

本仓由 [xiaolv-667/advanced_compiler_agent](https://github.com/xiaolv-667/advanced_compiler_agent) 派生。`team` 是本 Fork 的协作入口，`main` 保留上游基线。框架、参考库及历史交付沿用原目录。旧批次说明仅反映对应版本。
