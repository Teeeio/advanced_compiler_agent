![TileLang · Ascend 950PR](docs/assets/tilelang.svg)

# TileLang 算子迁移与性能优化

**[统一验收与复测标准](docs/acceptance/README.md)**　访存型看 MBU，计算受限型看 MFU。精度按 [75 项 TileOPs 原生规则](docs/acceptance/tileops-audit.md)逐例三轮全通过，性能预热后至少三次取中位数。S4 代表开发候选，正式验收单独核对。

团队在 `team` 分支协作，覆盖 **75 个算子、1,060 个用例**。可先提交迁移代码，也可以提交正在优化或暂时阻塞的版本。每次合并后自动生成逐算子报告，保留历次提交。

**[提交示例与报告演示](docs/guides/examples.md)**　·　[组员入门](docs/guides/quickstart.md)　·　[提交指南](CONTRIBUTING.md)　·　[75 算子与目标](docs/guides/catalog.md)　·　[最新进度与逐例报告](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/README.md)

**[问题与共用优化建议](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/problems.md)**　每 6 小时按路线汇总。提交前按[问题反馈实例](docs/guides/examples.md#问题反馈)填写 PR，已复现的共性问题可提请原语或编译器团队联合评估。

**做 Triton + OpenTile 调优**，先看 [环境安装、无卡检查和 950PR 最小测试](docs/guides/opentile.md)。已有环境可跳过安装。提交时选 `OpenTileIR`，从 [Add S1 示例](docs/guides/examples.md)开始，重新采集该路线的证据。

**补交原路线成果**请选 `AscendNPU-IR`，先看 [MoE 的 S4 候选材料](docs/guides/examples.md)。**优化中或等卡**可参考同页的 Amax S3。

## 用 Agent 接手

在仓库根目录启动 Agent，替换算子名后发送以下内容。

> 我负责 AddFwdOp。先读根目录 AGENTS.md，按项目入门指南核对分支、最新提交、用例、主指标和目标。列出已有证据与下一步，只读，不改代码、不用卡、不发 PR。

[Agent 工作约定](AGENTS.md) · [迁移、提交和失败补交的任务卡](docs/guides/agent-task.md) · [环境配置](docs/guides/setup.md) · [测量与复现](docs/reproduce.md)

## 提交一个算子

**[原 24 项达标成果补交](docs/guides/stages.md#历史达标算子补交)须到 S4。** 其余 51 项可分阶段提交。所有算子已有全量达标版本时，替换须到 S4 且均值不降低。Add 的 S1 示例仅供本地起稿。

1. 查[在途 PR](https://github.com/Teeeio/advanced_compiler_agent/pulls)，从最新 `team` 开 `submit/<算子名>-<简述>` 分支。只更新该算子的 `submission/`。
2. [按阶段准备材料](docs/guides/stages.md)。迁移中可暂缺经验，性能优化中可先交部分实测，验收候选须有全量结果和经验。共用原语和框架改动单独评审。
3. [自检并提交 PR](CONTRIBUTING.md)。组员可用团队仓或本人 Fork 的 `submit/` 分支向 `team` 提交。草稿只检查。正式提交通过后自动合并，缺件时按机器人回执在原分支补交。
4. 在[团队进度表](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/README.md)查覆盖、平均值、最佳版本和目标差距。自动合并记录开发进度，正式验收和经验准入另行确认。

### 提交示例与报告演示

| 真实提交 | 原始材料 | 同版报告 | 看点 |
|---|---|---|---|
| [S4 · #38](https://github.com/Teeeio/advanced_compiler_agent/pull/38) | [FusedMoEExperts](https://github.com/Teeeio/advanced_compiler_agent/tree/469ec2081540bbf1e011d36484a41c6e691820f7/operators/FusedMoEExpertsFwdOp/submission) | [11 例 · 91.166%](https://github.com/Teeeio/advanced_compiler_agent/blob/f6f63aea6af50a342df23439e586947be6521e0b/reports/operators/FusedMoEExpertsFwdOp.md) | 如何补齐经验和复现说明 |
| [S3 · #42](https://github.com/Teeeio/advanced_compiler_agent/pull/42) | [Amax](https://github.com/Teeeio/advanced_compiler_agent/tree/4c3aa7c88328a6d37fd1e8d9b4ab76e8753ac4e9/operators/AmaxFwdOp/submission) | [5 例 · 76.216%](https://github.com/Teeeio/advanced_compiler_agent/blob/f6f63aea6af50a342df23439e586947be6521e0b/reports/operators/AmaxFwdOp.md) | 如何补环境、交代卡点与回退 |
| [S4 · #40](https://github.com/Teeeio/advanced_compiler_agent/pull/40) | [FusedMoE](https://github.com/Teeeio/advanced_compiler_agent/tree/ded0fb14e8f645bb58d7c6d011599746447d7eb2/operators/FusedMoEFwdOp/submission) | [12 例 · 90.103%](https://github.com/Teeeio/advanced_compiler_agent/blob/f6f63aea6af50a342df23439e586947be6521e0b/reports/operators/FusedMoEFwdOp.md) | 如何分析刚过线的结果 |

表中均为 AscendNPU-IR 开发实测平均 MBU。[逐例解读与 PR 正文](docs/guides/examples.md) · [生成空白模板](templates/README.md)。报告由系统生成，无须另交。

## 本地检查和报告预览

在仓库根目录使用 Python 3.10+。不需要 NPU、额外依赖或模型服务。

```bash
python -B scripts/stages/check.py --list
python -B scripts/stages/check.py AddFwdOp --describe
python -B scripts/stages/check.py AmaxFwdOp
python -B scripts/stages/check.py AmaxFwdOp --preview
```

前三条只读。最后一条还会在 `reports/local/AmaxFwdOp/` 生成 `report.md` 和 `overview.svg`，不用提交。[查看可视化报告示例](docs/guides/examples.md#可视化报告)。

## 原交付快照

<!-- INVENTORY_START -->

| 交付包 | 申报直接达标 | 申报豁免 | 申报未达标 |
| ---: | ---: | ---: | ---: |
| **75** | 7 | 32 | 36 |

<!-- INVENTORY_END -->

以上统计为各算子原 `MANIFEST.yaml` 的历史申报。[原清单与分差](reports/README.md) · [旧豁免与差距](reports/gaps.md) · [MinP 历史复算示例 #1](https://github.com/Teeeio/advanced_compiler_agent/pull/1)。本轮已提交数以团队进度表为准，旧申报不自动转为已验收。

## 代码与资料

| 目录 | 内容 |
|---|---|
| [operators](operators/) · [reports](reports/) | 按算子组织的交付包、实验和可追溯的验收记录 |
| [TileOPs](TileOPs/) · [TileOPs-ascend950](TileOPs-ascend950/) | GPU 参考实现和昇腾后端 |
| [tilelang-mlir-ascend-950](tilelang-mlir-ascend-950/) | TileLang 编译环境与 Agent 工作流 |
| [scripts](scripts/) · [模板入口](templates/) | 环境配置、分阶段检查、逐例草稿与历史模板 |
| [docs](docs/) · [knowledge](knowledge/) | 项目指南、验收标准和经验记录 |
| [environment](environment/) · [archive](archive/) | 工具链快照、配套安装包、早期迁移资料和历史镜像 |

本仓派生自 [xiaolv-667/advanced_compiler_agent](https://github.com/xiaolv-667/advanced_compiler_agent)。`team` 用于协作，`main` 保留上游基线。[旧路径对照](archive/README.md)可用于定位旧报告中的引用。
