# 第一次提交算子实验

团队仓是 [Teeeio/advanced_compiler_agent](https://github.com/Teeeio/advanced_compiler_agent/tree/team)。从 `team` 开分支，向 `team` 提 PR。`main` 保留[上游仓库](https://github.com/xiaolv-667/advanced_compiler_agent)基线。

## 1. 选定一个算子

先读 [CONTRIBUTING.md](../../CONTRIBUTING.md) 和 [AGENTS.md](../../AGENTS.md)。使用 Agent 时，填好[任务卡](agent-task.md)。

下面用 Bash 演示首次克隆和开分支。已有工作副本时，先核对仓库和分支。若找不到 `team`，请向维护者确认，勿改从 `main` 开工。

```bash
git clone --branch team https://github.com/Teeeio/advanced_compiler_agent.git &&
cd advanced_compiler_agent &&
git switch -c feat/op-RMSNormFwdOp-tail
```

## 2. 为这次实验建独立目录

示例使用 `RMSNormFwdOp`。请换成分配给你的算子和未使用的实验 ID。以下命令在仓库根目录执行。

```bash
op=RMSNormFwdOp
id=20261221-rmsnorm-tail
dir="operators/$op/experiments/$id"
mkdir -p "operators/$op/experiments"
mkdir "$dir" && cp templates/{experiment.yaml,environment.json,results.jsonl,experience.yaml} "$dir/"
```

把四份模板的示例内容全部替换为本次记录。按[团队提交规范](review.md)核对来源和缺失项。不要覆盖历史实验。

## 3. 生成报告并自检

```bash
python scripts/generate_report.py "$dir" &&
python scripts/check_submission.py "$dir"
```

打开生成的 `report.md`，对照原始记录核实用例数、单位和未测项。检查失败时先修正源文件，再重新生成。脚本检查不能代替真机验收。

## 4. 发起 PR

只暂存本次实验和关联代码，用 `git diff --cached --name-only` 检查文件范围。确认后提交，再将功能分支发布到你有写权限的仓库。填写 [PR 模板](../../.github/PULL_REQUEST_TEMPLATE.md)，在 GitHub 核对目标仓为 `Teeeio/advanced_compiler_agent`、目标分支为 `team`，来源为自己的功能分支。
