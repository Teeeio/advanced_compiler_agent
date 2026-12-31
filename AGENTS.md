# Agent 接手规则

本仓协作目标是让 75 个算子的每次进展都可复核。先确定组员交给你的算子与任务，再决定是否写文件、用卡或发布。

## 验收和复测先读

所有算子、两条 IR 路线的验收测试和复测，先读[统一执行口径及四份原文](docs/acceptance/README.md)。**2026-12-30 团队修订优先**。访存型看 MBU，计算受限型看 MFU。逐算子读 `scripts/stages/catalog.json` 的主指标和目标，不照抄附件中的全 MFU 规则，不自行改线。

先查[逐算子比较器](docs/acceptance/tileops-audit.md)，按[复测步骤](docs/acceptance/tileops.md)在对应 TileOPs 环境独立执行 `python -B scripts/validation/acceptance.py <算子名> --audit`，再用 `--template` 生成新表。确认 `precision.metric: tileops`。禁止套用历史阈值、通用 allclose 或自选容差。原测试只覆盖部分输出时必须列出缺口。

全量 pytest 通过后，同一份 GPU 输入和参考输出逐例调用 `compare_three`，三轮全部输出及原生分布检查均须通过。性能预热后至少三次取设备净耗时中位数，保留原始值与波动，逐例算双指标再等权汇总。缺证据或独占条件不能判通过。S1–S4 开发提交继续走原有检查，开发均值、旧报告和 CI 合并均不代表正式验收。

| 用户交给你的事 | 先读 | 交还给用户 |
|---|---|---|
| 初次上手、帮忙选基线 | [上手指南](docs/guides/quickstart.md) · [任务卡](docs/guides/agent-task.md) | 当前版本、任务范围、用例、主指标、已有证据和下一步 |
| 迁移或调优 | [分阶段规则](docs/guides/stages.md) · [设备复现](docs/reproduce.md) | 实际生效的实现、可复核记录、失败和未测项 |
| 整理已有结果、提交或补交 | [提交与报告实例](docs/guides/examples.md) · [提交步骤](CONTRIBUTING.md) · [评审清单](docs/guides/review.md) | 自检结果、PR 状态、报告和待处理问题 |

## 开始前

1. 在根目录核对 `git remote -v`、`git status -sb` 和 `git rev-parse HEAD`。目标是 `Teeeio/advanced_compiler_agent:team`。尊重已有改动，不重置他人的工作。进入子项目后还要读该目录的规则。
2. 用 `python -B scripts/stages/check.py --list` 找到分配的算子，再用 `python -B scripts/stages/check.py AddFwdOp --describe` 查询当前开发用例和计时口径。把示例名换成实际算子。若输出 `case_set`，按[旧交付测试](docs/guides/legacy-tests.md)取证。无分工或只有入门请求时只读，不替用户认领或发起 PR。
3. 对照 `operators/<算子名>/submission/`、[团队进度](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/README.md) 和该算子现有 PR。`MANIFEST.yaml` 和原验收报告供追溯，负责人、成绩与豁免结论不能直接照搬。确认基线提交和本轮要解决的问题。
4. 新工作优先走 OpenTileIR。原 AscendNPU-IR 路线已有同口径 70% 及以上成绩时可继续优化。切换路线时重新验证。只公开获准发布的实现和证据，不提交私库内容、凭据、内网地址、个人路径或整套环境。

## 研发与取证

- 做 Triton + OpenTile 调优先读[环境指南](docs/guides/opentile.md)，先执行 `bash scripts/setup/opentile/ot.sh check`。区分提交字段、编译目标和实机结果。已有环境能用就复用，获准后才构建依赖或在指定逻辑卡上做最小测试。仅整理提交材料时跳过环境搭建。
- 只使用已获授权的卡位和时段。先核对设备健康、映射、工具链与实际加载路径。不可重置卡、绕过调度或改动其他人的任务。环境不符时记录差异，继续可做的离线工作。释放本轮占用的资源。
- 冻结当前开发用例、输入、类型、种子、容差、参考实现、分母和计时边界。先验正确性，再做同条件对照。保留失败、未测与回退。不得把历史复算、910 探索或别人的样本写成本轮 950PR 成绩。
- 以当前用例的 `case_id` 为单位，保留 shape 与 dtype。模型名只用于分组。访存型看 MBU，计算受限型看 MFU，按算子规则核对目标。未测全不报全量均值。没有经验时按实际阶段交接，不编造结论。

## 提交与跟进

先看 `--describe` 的 `historical_backfill`。原 24 项补交须到 S4，已合并的 S1 也适用。其余算子可分阶段提交。替换 `team` 上已全量达标的实现须为 S4，同一用例版本的均值不可降低。切换路线须重新实测。用例版本变化时按新版本独立判定达标并保留原版报告，证据不足时按[补交规则](docs/guides/stages.md#历史达标算子补交)请维护者核对。

补交旧成果显式选择实际路线 `AscendNPU-IR`。首次用 `--init`，已有提交用 `--templates` 取[本地草稿](templates/README.md)。原 24 项补交不计新增达标。不要把草稿、演示数据、其他路线的成绩或本地预览作为本轮证据。

一个 PR 只更新 `operators/<算子名>/submission/`，分支为 `submit/<算子名>-<简述>`。组员可从团队仓或本人 Fork 向 `Teeeio/advanced_compiler_agent:team` 提交。先核对身份及目标仓，不重复开 PR。公共框架、原语、计时器或规则变更单独评审。保留旧交付包，不手改生成的进度表或报告。

每个算子 PR 的**正文**必须按[问题反馈示例](docs/guides/examples.md#问题反馈)列出当前路线仍未解决的问题。查[问题汇总](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/problems.md)，保留仍存在的旧问题，移除已解决项。逐条区分已复现的现象与待验证的推测。阻塞、用例失败或 S3 未全量达标时必须写出问题，根因不明就写已知事实。

1. 按[提交步骤](CONTRIBUTING.md)准备材料和本地 PR 正文。按证据选阶段，阻塞情况另填。检查源码和结果来自同一版本，再更新摘要。执行 `git fetch https://github.com/Teeeio/advanced_compiler_agent.git team` 后运行 `python -B scripts/stages/check.py <算子名> --base FETCH_HEAD --pr-body <正文文件>`，检查暂存差异及敏感信息。
   自检通过后，打开 `reports/local/<算子名>/report.md` 和同目录的 `overview.svg`，按[示例](docs/guides/examples.md#可视化报告)核对覆盖、均值与差距、最好和最差用例。根据证据提炼改动、瓶颈和下一步。短备注从 `summary`、`blocker`、`next` 自动生成，有误就修订源字段并重跑。不要手绘或提交这两个文件。
2. 只有获得发布授权后才推送和开 PR。草稿仅检查。准备好自动合并再提交正式 PR 或转为 Ready。不要直推 `team`、`main` 或上游，不自行合并。
3. 失败时读取原 PR 的检查摘要。只缺反馈时编辑原 PR 正文即可复查，材料有误时修正并推回原分支。合并后确认报告已发布，核对逐例数值、阶段和提交号。若只完成本地检查或发布仍在运行，明确说明当前状态和后续入口。
4. 合并记录开发进度。正式验收、豁免、经验进入生产库分别由维护者确认，不得自行授予。
