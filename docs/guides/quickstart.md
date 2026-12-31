# 从零接手一个算子

**先在本机跑通一次只读检查。** 这一步需要 Git 和 Python 3.10+，不需要 NPU、CANN、模型服务或仓库写权限。以下命令在 Bash 中运行，Windows 可使用 Git Bash。

准备开始 Triton + OpenTile 调优时，在 Linux 开发机按[环境指南](opentile.md)检查工具链。可以把[环境任务卡](agent-task.md#准备-triton--opentile-环境)直接交给 Agent。

## 1. 拿到团队版本

首次下载用下列命令。已有工作副本的组员跳过克隆，先检查远端、分支和未提交改动。

```bash
git clone -c core.autocrlf=false --branch team --filter=blob:none https://github.com/Teeeio/advanced_compiler_agent.git
cd advanced_compiler_agent
git remote -v
git status -sb
python --version
```

目标仓为 [Teeeio/advanced_compiler_agent](https://github.com/Teeeio/advanced_compiler_agent/tree/team)。`team` 用于协作，`main` 保留上游基线，`stage-reports` 只存自动生成的报告。源码和结果按字节校验，保留 LF 换行。如果本机只有 `python3`，后续命令统一替换。

## 2. 读懂一份真实提交

[打开示例页](examples.md) 对照 Amax 的第一行结果、报告中的耗时与差值。第四条命令在终端预览，同时写入 `reports/local/AmaxFwdOp/` 下的 `report.md` 和 `overview.svg`，不上传也不更新台账。只读任务执行前三条即可。

```bash
python -B scripts/stages/check.py --list
python -B scripts/stages/check.py AmaxFwdOp --describe
python -B scripts/stages/check.py AmaxFwdOp
python -B scripts/stages/check.py AmaxFwdOp --preview
```

前两条用于查完整算子名、考核指标和当前开发用例。第三条只读核对 [Amax 提交目录](../../operators/AmaxFwdOp/submission/)。[首次 S3 提交](https://github.com/Teeeio/advanced_compiler_agent/pull/42)测完了 5 例，平均 MBU 为 76.216%。材料完整就能记录阶段进展，均值低于目标仍需继续优化。以当前版本输出为准。

## 3. 确认自己要做的任务

在 [75 算子一览](catalog.md)找完整名称。向负责人确认算子、当前责任人和工作范围。先查[最新进度](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/README.md)与[未合并 PR](https://github.com/Teeeio/advanced_compiler_agent/pulls)，避免两人同时替换同一个快照。下面用 `AddFwdOp` 演示查询，不要直接认领示例。

```bash
python -B scripts/stages/check.py AddFwdOp --describe
git log -1 -- operators/AddFwdOp/submission
```

在进度表点击算子名，即可打开[逐例页面，例如 Add](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/AddFwdOp.md)。尚无新提交时，页面先列原登记人、主指标、目标和待测用例。这不代表原成果丢失。有人按新流程提交后，再按责任人、阶段和实测结果跟进。

| 要确认的事 | 证据位置 |
|---|---|
| 当前做到哪一步 | `operators/<算子名>/submission/` 下的元信息、候选实现和经验。没有新版提交时查旧交付包，先复核来源 |
| 算子做什么、有哪些输入 | [GPU 参考](../../TileOPs/)和[昇腾后端](../../TileOPs-ascend950/)，例如 Add 的 [GPU 规范](../../TileOPs/src/tileops/manifest/spec/elementwise_binary.yaml)与[昇腾规范](../../TileOPs-ascend950/src/tileops/manifest/spec/elementwise_binary.yaml) |
| 哪些用例决定成绩 | `--describe` 的当前开发用例。输出 `case_set` 时按[旧交付测试包](legacy-tests.md)运行。同一模型的不同场景、形状和数据类型逐一核对 |
| 哪一版可作基线 | 已有报告中的代码提交、工具链、用例版本、计时协议和原始样本。比较收益前先对齐这些条件 |

## 4. 选择下一步

- **用自己的 Agent**　把仓库根目录作为工作目录，复制[入门或提交任务卡](agent-task.md)。让它先读 [AGENTS.md](../../AGENTS.md)，再说明任务权限。
- **已有本地成果**　按[提交指南](../../CONTRIBUTING.md)整理实现和当前证据。迁移到一半、等待卡位或有失败记录也可交接。
- **需要真机**　核实分配的卡位和环境，按[安装说明](setup.md)与[复现指南](../reproduce.md)做最小正确性测试。原站点锁和本轮计分环境可能不同，按[本轮规则](stages.md)核对实测配置。使用框架内置 Agent 时另读[子项目约定](../../tilelang-mlir-ascend-950/AGENTS.md)。
- **首次发 PR**　在 [GitHub 通知设置](https://github.com/settings/notifications)启用参与讨论及被提及的邮件通知。已获协作权限或已登记来源仓库的组员，可用自己的 Fork 创建 `submit/` 分支向团队仓 `team` 提交。按[问题反馈示例](examples.md#问题反馈)填写正文。检查失败时，说明错误直接编辑原 PR 正文，材料错误修正后推回原分支。
