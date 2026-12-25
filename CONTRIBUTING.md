# 向团队仓提交算子进度

**一个 PR 提交一个算子的当前版本。** 75 个算子都走 `operators/<算子名>/submission/`。可以先交迁移代码、部分实测或遇阻的进度。通过审核后，系统生成逐例报告并更新台账，历史版本由 Git 保存。

[初次上手](docs/guides/quickstart.md) · [可复制给 Agent 的任务卡](docs/guides/agent-task.md) · [阶段与文件规则](docs/guides/stages.md) · [评审清单](docs/guides/review.md) · [团队进度](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/README.md)

## 1. 选对阶段

| 目前手头有的证据 | `stage` | 要提交什么 |
|---|---|---|
| 已有实现，尚未验证 | S1 `migration` | 元信息、实现 |
| 有正确性测试记录 | S2 `correctness` | 再加环境与逐例记录，保留失败原因 |
| 已有可复核性能样本 | S3 `optimization` | 至少一例性能实测，允许部分覆盖或未达线 |
| 全部官方用例正确，主指标均值达到目标 | S4 `candidate` | 全量证据、复现说明、结合用例的经验 |

阶段反映证据，状态反映当前工作。等卡、缺依赖时标 `blocked` 并填原因。S1 至 S3 允许经验待补，已有失败教训也值得记录。S5 正式验收由维护者单独确认。

## 2. 开分支或接续原 PR

命令使用 Bash，在仓库根目录执行。以下假定 `origin` 指向 `Teeeio/advanced_compiler_agent`，示例名、分支简述和署名换成自己的。先确认分工、[在途 PR](https://github.com/Teeeio/advanced_compiler_agent/pulls) 和未提交改动。

```bash
git remote -v
git status -sb
op=AddFwdOp
dir="operators/$op/submission"
python -B scripts/stages/check.py "$op" --describe
```

- **首次提交或上次已合并**　从最新 `team` 开新分支。旧 PR 已合并后，不再向原分支补交。
- **原 PR 还在审核**　切回该 PR 的源分支，直接更新材料，跳过下面的建分支步骤。
- **其他人正在提交同一算子**　先协商基线与负责范围。不要用自己的快照覆盖对方的新结果。

```bash
git fetch origin team
git switch --no-track -c "submit/$op-first-port" origin/team
```

## 3. 整理提交包

首次创建时，将 `your-github-name` 改为团队约定的本人署名。新工作优先使用 OpenTileIR。**若已有 `submission/`，跳过初始化**，在原目录更新本轮材料。

```bash
python -B scripts/stages/check.py "$op" --init --owner your-github-name --route OpenTileIR
```

1. 将本轮实际实现放入 `candidate/`，按[文件规则](docs/guides/stages.md)填写 `submission.json`。写清做了什么、阻塞在哪、下一步做什么。
2. 有实测时整理 `environment.json` 和 `results.jsonl`。可[导入官方 runner 记录](docs/guides/import-run.md)。逐例保留 shape、数据类型和计时样本。换实现或路线后不能沿用旧结果。没有测量时不要填零或粘贴示例数据。
3. 在 `experience.md` 记录有效方法、失败试验、适用范围和下一步。S4 还要给出 `candidate/README.md` 复现步骤。不要在 PR 中另建报告或维护手写版本表。

## 4. 自检和发布

先亲自核对实现和实测记录确实来自同一版。`--seal` 计算摘要并检查材料，不能证明代码真的跑过。下列检查不占用 NPU。

```bash
python -B scripts/stages/check.py "$op" --seal
python -B scripts/stages/check.py "$op"
git add -- "$dir"
git diff --cached --name-status
git diff --cached --check
```

有错误先修正，再执行检查。确认暂存区只含该算子的公开材料。获得发布授权后执行以下操作，提交说明改成本轮内容。

```bash
git commit -m "ops($op): record initial port and next validation"
git diff --name-status origin/team...HEAD
git push -u origin HEAD
```

[创建 PR](https://github.com/Teeeio/advanced_compiler_agent/compare) 时确认目标为 **`Teeeio/advanced_compiler_agent` 的 `team`**，来源为刚推送的 `submit/…` 分支。按[模板](.github/PULL_REQUEST_TEMPLATE.md)写明阶段和证据。已有 PR 只需继续推送。

**未准备好合并时保持 Draft。** 同仓受信成员的 `submit/` 非草稿 PR 在审核通过后自动合并。个人 Fork 或其他分支需要维护者处理。框架、共享原语、计时脚本和规则变更另开 PR。

## 5. 读回执，确认报告

- **审核失败**　看 PR 里的机器人评论和 [Actions 摘要](https://github.com/Teeeio/advanced_compiler_agent/actions/workflows/operator-stage.yml)。在原分支修正、自检、提交并推送。失败版本不会更新进度。
- **审核通过**　确认 PR 已合并、报告已发布，再从回执打开这一版的逐例报告。在线台账每 10 分钟拉取一次。若报告发布失败，保留 PR 链接交维护者重跑发布，无需重复提交。
- **邮件**　在 [GitHub 通知设置](https://github.com/settings/notifications)开启参与讨论、被提及的邮件通知。详细回执来自机器人评论。GitHub 原生合并或运行状态邮件另行显示。

参考 [Amax S3 缺件后补交](https://github.com/Teeeio/advanced_compiler_agent/pull/42) 和 [FusedMoE S4 候选](https://github.com/Teeeio/advanced_compiler_agent/pull/40)。这些回执记录的是开发进度，不授予正式验收或生产经验库准入。

<details>
<summary>仅供追溯 · MinP 旧实验复算</summary>

[旧示例 PR #1](https://github.com/Teeeio/advanced_compiler_agent/pull/1) 和 [五份实验文件](https://github.com/Teeeio/advanced_compiler_agent/tree/feat/op-MinPMaskFwdOp-replay/operators/MinPMaskFwdOp/experiments/20261210-minp-replay)使用旧协议，专用于复算历史样本。复算需独立目录、Python 3.10+ 和 PyYAML。

```bash
git clone --filter=blob:none -b feat/op-MinPMaskFwdOp-replay https://github.com/Teeeio/advanced_compiler_agent.git minp-example
cd minp-example
python -m pip install PyYAML
python scripts/replay_minp.py --check
python scripts/check_submission.py operators/MinPMaskFwdOp/experiments/20261210-minp-replay --base origin/team
```

</details>
