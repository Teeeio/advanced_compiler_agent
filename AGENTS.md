# Agent 工作约定

## 分阶段试点

AmaxFwdOp、FusedMoEExpertsFwdOp、FusedMoEFwdOp 的新提交优先遵守[分阶段提交](docs/guides/stages.md)。使用 `submit/<算子名>-<简述>` 和单算子 submission 目录。按实填写阶段及阻塞，复核源码与证据摘要。S4 的 experience.md 必须结合具体用例解释原理、结果、失败与下一步，不得编造。运行 `python -B scripts/stages/check.py <算子名>`。提交 Agent 不手工合并，CI 仅自动合并符合试点规则的非草稿 PR。不得自行标记正式验收。

目标是让每次算子改动可以重放、比较和评审。先读 [贡献指南](CONTRIBUTING.md) 和[评审规范](docs/guides/review.md)。进入子项目时再读该目录的规则。

## 开始前

1. 确认本次任务的算子、负责人、目标设备、允许的文件范围和可执行操作。核对 `git remote -v`、当前分支及未提交的工作。每个算子从本 Fork 的 `team` 分支独立开 `feat/op-<算子名>-<简述>`。
2. 读 `operators/<算子名>/MANIFEST.yaml`、原报告与原始用例。冻结用例 ID、形状、dtype、输入、容差、参考实现和计时范围。说明这轮想验证的假设。
3. 只使用已分配的设备。按[复现指南](docs/reproduce.md)核实机型、驱动、工具链和卡位。无授权或设备异常时，保留离线结果和阻塞原因。不得绕过调度、重置设备或关闭他人的任务。

## 操作与取证

- 保留基线和历史结果。新实验放在 `operators/<算子名>/experiments/<实验ID>/`，只写本轮证据和关联实现。公共框架变更另开 PR。
- 确认运行时加载的源码。记录基线、候选各自的源码路径和版本。先校验输出，再在同输入、同硬件、同协议下交替测量。逐例保留原始耗时、失败、跳过、未测和回退原因。
- 区分 `measurement` 与 `historical_replay`。同设备参考、GPU 精度对照、计时和性能豁免分别说明。未经验证的项明确写出。910 系列结果仅用于对应设备的实验。
- 不为提高指标修改工作负载、参考答案、容差、分母或计时边界。不得手工改生成表、覆盖原始样本、将历史数据写成本轮真机实测，或把候选经验直接写入生产知识库。
- 凭据、服务器地址、用户目录、原始大文件及无关日志留在运行环境。提交可公开的最小证据。

## 交接前

```bash
python scripts/generate_report.py "$dir"
python scripts/check_submission.py "$dir"
python scripts/validation/generate_index.py --check
```

`dir` 为本次实验目录。逐项解决错误，报告实际命令、结果、未验证范围和下一步。提交后用 `python scripts/check_submission.py "$dir" --base origin/team` 检查分支差异。

获得发布授权后才可以推送功能分支或开 PR。目标为 `Teeeio/advanced_compiler_agent:team`。使用 [PR 模板](.github/PULL_REQUEST_TEMPLATE.md)，不要直接推送 `team`、`main` 或上游，不自行合并。验收与经验准入由复验和评审分别决定。
