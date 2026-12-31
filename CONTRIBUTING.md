# 向团队仓提交算子进度

涉及验收或复测，先读[统一口径与原文](docs/acceptance/README.md)。开发 PR 按 `--describe` 查询到的开发用例版本取证，保留同版原始采样。复测记录单独留档并在 PR 注明证据位置和缺项。

**一个 PR 提交一个算子的当前版本。** 75 个算子都走 `operators/<算子名>/submission/`。合并后系统生成逐例报告并更新台账，历史版本由 Git 保存。

[初次上手](docs/guides/quickstart.md) · [可复制给 Agent 的任务卡](docs/guides/agent-task.md) · [阶段与文件规则](docs/guides/stages.md) · [评审清单](docs/guides/review.md) · [团队进度](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/README.md)

**先对照一份真实提交。** [材料、审核回执和报告放在同一页](docs/guides/examples.md)。原路线补交看 #38，优化中看 #42，切换 OpenTileIR 看 Add 的 S1 写法。

## 1. 选对阶段

先查 `--describe`。若 `historical_backfill` 为 `true`，按[原 24 项补交步骤](docs/guides/stages.md#历史达标算子补交)交 S4，旧 S1 合并后也一样。其余 51 项可按下表提交。若 `team` 已有全量达标版本，任何路线的新版本都必须达到 S4。同一用例版本的主指标均值不得降低。Add 的 S1 示例仅用于本地起稿。

| 目前手头有的证据 | `stage` | 要提交什么 |
|---|---|---|
| 已有实现，尚未验证 | S1 `migration` | 元信息、实现 |
| 有正确性测试记录 | S2 `correctness` | 再加环境与逐例记录，保留失败原因 |
| 已有可复核性能样本 | S3 `optimization` | 至少一例性能实测，允许部分覆盖或未达线 |
| 当前开发用例全部正确，主指标均值达到目标 | S4 `candidate` | 全量证据、复现说明、结合用例的经验 |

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
git fetch https://github.com/Teeeio/advanced_compiler_agent.git team
git switch --no-track -c "submit/$op-first-port" FETCH_HEAD
```

## 3. 整理提交包

首次创建将 `your-github-name` 改为本人署名。以下示范**补交原 AscendNPU-IR 成果**。新做 OpenTileIR 时把路线参数改为 `--route OpenTileIR`。已有 `submission/` 的算子跳过初始化，直接更新原目录，切换路线要同步修改元信息并重新取证。

```bash
python -B scripts/stages/check.py "$op" --init --owner your-github-name --route AscendNPU-IR
```

初始化同时在 `reports/local/<算子名>/` 生成[四份配套草稿](templates/README.md)。已有提交可用 `python -B scripts/stages/check.py "$op" --templates` 单独补齐草稿。只把填好的材料放到 `$dir`。

1. 将本轮实际实现放入 `candidate/`，按[文件规则](docs/guides/stages.md)填写 `submission.json`。写清做了什么、阻塞在哪、下一步做什么。
2. 有实测时整理 `environment.json` 和 `results.jsonl`。若 `--describe` 有 `case_set`，按[旧交付开发测试](docs/guides/legacy-tests.md)导出该版证据。其余算子可[导入官方 runner 记录](docs/guides/import-run.md)。逐例保留 shape、数据类型和计时样本。换实现或路线后不能沿用旧结果。没有测量时不要填零或粘贴示例数据。
3. 在 `experience.md` 记录有效方法、失败试验、适用范围和下一步。S4 还要给出 `candidate/README.md` 复现步骤。不要在 PR 中另建报告或维护手写版本表。

## 4. 用同一个入口生成正文、自检和发布

先核对实现和实测记录来自同一版。`--seal` 计算文件摘要并检查材料。以下步骤无需用卡，使用 Python 3.10+、Git 和联网环境。发布前用 `gh auth status` 确认 GitHub CLI 已登录正确账号。

```bash
python -B scripts/stages/check.py "$op" --seal
python -B scripts/stages/submit.py "$op"
```

入口拉取团队仓最新 `team` 并用该版本规则检查材料和正文。首次生成 `reports/local/<算子名>/pr.md`，保留已有正文。按[问题反馈示例](docs/guides/examples.md#问题反馈)填入当前路线仍存在的问题，包含前次遗留项。无遗留时可填「暂无」。阻塞、用例失败或 S3 未全量达标时须写具体问题。修改后再次运行入口。材料改动后检查已有 `pr.md` 是否仍与本轮证据一致，也可先移走旧文件再生成。

自检通过后，打开同目录的 `report.md` 和 `overview.svg`，对照原始记录核实覆盖、主指标、目标差距和极值用例。短备注取自 `submission.json` 的 `summary`、`blocker`、`next`。这三个本地文件均不提交。[查看 #153 的核对示例](docs/guides/examples.md#可视化报告)

```bash
git add -- "$dir"
git diff --cached --name-status
git diff --cached --check
```

有错误先修正，再执行检查。确认暂存区只含该算子的公开材料。获得发布授权后执行以下操作，提交说明改成本轮内容。

```bash
git commit -m "ops($op): record initial port and next validation"
git diff --name-status FETCH_HEAD...HEAD
```

**选择推送位置。** 有团队仓写权限时执行 `git push -u origin HEAD`。没有写权限时，先在 GitHub 创建个人 Fork，再执行下列命令。先确认 Fork 的实际地址，示例假定团队仓叫 `origin`，自己的 Fork 叫 `mine`。已经配置过 `mine` 就跳过第一行。

```bash
git remote add mine https://github.com/your-github-name/advanced_compiler_agent.git
git push -u mine HEAD
```

若用个人 Fork 提交，GitHub 可能默认选到上游。请核对下方目标仓库和分支。OpenTile 私有镜像只供拉取，不向这些仓库推送算子。

**用同一入口发布。** 获得授权后，选择下列一条命令。入口重新按最新 `team` 规则检查，核对已推送的提交与本地材料，再用刚检查的同一份 `pr.md` 向 `Teeeio/advanced_compiler_agent:team` 发布。命令不会替你提交或推送代码。用个人 Fork 时将 `OWNER` 换成自己的 GitHub 用户名，分支换成实际已推送的分支。

```bash
# 团队仓的当前分支
python -B scripts/stages/submit.py "$op" --publish

# 个人 Fork 的分支
python -B scripts/stages/submit.py "$op" --publish --head "OWNER:submit/$op-first-port"
```

创建 PR 时可加 `--draft`。非草稿 PR 通过单算子审核后会自动合并。框架、共享原语、计时脚本和规则变更另开 PR。

**补交或改正文时沿用原 PR。** 以下以新增问题反馈为例，在原 PR 的源分支运行，把 `157` 换成实际编号。首次执行会从原 PR 载入正文，已有 `pr.md` 时先确认它对应本 PR。若同时修改材料和正文，先将 PR 转为草稿，在原分支提交并推送修正，核对一致后再转为 Ready。只改正文无需空提交。

旧分支还没有 `submit.py` 时，仍在原分支的工作目录运行下列命令，把脚本路径换成另一份最新 `team` 工作副本中的 `scripts/stages/submit.py`。只补正文无需先为取得脚本改动原分支。

```bash
python -B scripts/stages/submit.py "$op" --pr 157
# 更新本地 pr.md，确认自检通过并获得发布授权后更新原 PR
python -B scripts/stages/submit.py "$op" --pr 157 --publish
```

个人 Fork 的 PR 请用自己的 GitHub 账号创建。审核会核对作者与来源仓库所有者的 GitHub ID。已获团队仓协作权限的成员可直接使用。尚未接受邀请的组员也可由维护者在 [team 的名单](scripts/stages/ci.py)中登记作者和来源仓库 ID。未登记且没有协作权限时，保留原 PR，联系维护者核对即可。自动流程不会删除个人仓库的分支。

## 5. 读回执，确认报告

合并前，CI 用提交材料独立生成并校验报告。合并后，`stage-reports` 分支的 `reports/operators/<算子名>.md` 内嵌总览图。核对历史版本时，按 `team` 合并提交的完整 SHA 查看 `reports/versions/<算子名>/<合并提交完整SHA>.svg`。原 24 项补交只更新已有进度，不计新增达标。

- **自动审核**　提交、更新、重开 PR、修改目标分支或结束草稿时触发。GitHub 按每 15 分钟的计划补查，可能延迟。常规算子 PR 自动合并后也会补查。投错目标分支、来源分支未用 `submit/` 或混入旧版目录时，机器人在原 PR 提醒组员如何修正。同一版本的同类提醒只发一次。公共修复由维护者单独评审。
- **审核失败**　机器人在原 PR 中 @ 提交人，列出原因、位置、修改建议和复查命令。若正文仍是模板或缺少问题反馈，用第 4 节的 `--pr` 补齐原正文。若实测平均低于当前提交要求，回执会列出当前成绩和目标，按证据继续优化或在规则允许时提交真实阶段。材料有误时修正后推回原分支。失败版本不合并、不计入进度。
- **问题汇总**　GitHub Actions 按每 6 小时的计划扫描 PR，另支持手动触发。[查看问题与来源](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/problems.md) · [如何评估共性改动](docs/guides/review.md#共性问题评估)
- **合并成功**　保留 GitHub 原生合并通知，机器人不再追加成功评论。打开 PR 的 `operator/stage` 检查详情，进入对应运行的 **Summary** 查看中文摘要和该版报告。也可从[进度表](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/README.md)查看最新报告。在线台账每 10 分钟拉取一次。若报告发布失败，把 PR 链接交维护者重跑发布，无需重复提交。
- **邮件**　在 [GitHub 通知设置](https://github.com/settings/notifications)开启参与讨论和被提及的邮件通知。个人订阅的 Actions 运行通知独立发送。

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
