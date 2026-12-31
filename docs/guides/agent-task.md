# 可直接交给 Agent 的任务卡

## 验收或复测

```text
按 AGENTS.md 和 docs/acceptance/README.md 复测 <算子名>，保留四份原文与团队修订的区别。
按 docs/acceptance/tileops-audit.md 选来源。列出 case_id、主指标、目标、源码版本、原生比较器、GPU 对照与授权设备条件。
按 docs/acceptance/tileops.md 用 scripts/validation/acceptance.py 依次做 --audit、--template、取证和 --evidence。
全量 pytest 通过后用 compare_three，逐例复用同一 GPU 输入包，三轮全输出及原生分布检查均须通过。
禁止沿用旧标量阈值。只有部分对照时列出缺项。实测须独占 950PR，性能取预热后至少三次的中位数。
提交逐例双指标、原始值、波动和等权均值。未测、未确认和失败分开列，不用开发阶段均值代填。
```

从仓库根目录启动 Agent。按需要复制一段，把尖括号内容换成真实信息。请勿把登录凭据、内部机器地址或私有代码粘贴到公开 PR。

## 第一次接手，只读

```text
我负责 <算子名>。先读 AGENTS.md 和 docs/guides/quickstart.md。
确认团队仓和当前分支，用 scripts/stages/check.py 的 --describe 查看我的算子。
查最新提交、报告、原交付包、在途 PR 和 stage-reports 分支的 reports/problems.md。列出基线提交、实现入口、当前开发用例数、
主指标与目标、最低用例及尚缺证据。区分当前进度和历史申报。
告诉我下一次最小验证需要做什么。只读，不改代码、不用卡、不发 PR。
```

## 准备 Triton + OpenTile 环境

```text
我负责 <算子名>，走 Triton + OpenTile。先读 AGENTS.md 和 docs/guides/opentile.md。
在 Linux 开发机执行 bash scripts/setup/opentile/ot.sh check，已有环境通过就直接复用。
允许新建环境的目录  <未提供则只检查，不拉取和构建>
依赖来源  <获授权的镜像前缀，或组内可信的 OT_OFFLINE_DIR 离线包目录>
HiDevLab 不能直连 GitHub 时按指南走离线安装，核对系统和清单，缺包就先停，不在机器上保存账号凭据。
已分配的逻辑卡号和时段  <未提供则不上卡>
如果需要安装，只在指定的新目录按指南构建，记录实际版本。不要改共享环境。
得到授权且确认设备映射、健康和时段后才运行 smoke。核对本算子的编译器说明。
告诉我检查结果、是否实际执行了内核、缺失项和下一条命令。不要发布代码或成绩。
```

## 继续迁移或优化

```text
算子和责任人  <算子名> / <组内统一署名>
路线与本轮目的  <OpenTileIR 或 AscendNPU-IR> / <要验证的改动>
现有代码和数据  <本地路径或提交号，无则填待定位>
可用设备与时段  <已分配的环境与卡位，或仅离线>
发布范围  <仅整理本地材料 / 允许开草稿 PR / 允许提交正式 PR 并自动合并>

先读 AGENTS.md、CONTRIBUTING.md 和 docs/guides/stages.md。确认分工与在途 PR。
先用 python -B scripts/stages/check.py <算子名> --describe 查当前开发用例和计时协议。
如果输出 case_set，按 docs/guides/legacy-tests.md 取证。核对实际加载的代码和工具链，选择有代表性的薄弱用例验证假设，
先检查正确性，再比较同条件下的性能。有效后扩大覆盖，保留失败和回退。
只在授权范围内操作。缺设备时继续整理可核对的离线成果，写清阻塞与下一步。
按证据准备当前阶段的 submission，执行自检，列明改动和证据来源。
```

## 将已有本地成果提交到团队仓

先用[真实示例](examples.md)选阶段。补交旧路线时用 `AscendNPU-IR`，原始数据在本机，不要把私有文件或服务器路径写进公开 PR。

```text
请按 AGENTS.md、CONTRIBUTING.md 和 docs/guides/stages.md 提交 <算子名>。
责任人 <组内统一署名>，技术路线 <路线>。本地实现和本轮原始记录在 <位置>。
只处理这一项，使用已有证据，不调用设备。已授权的发布范围为 <草稿或正式 PR>。
先核对源码指纹、输入、单位、逐例记录与旧版差异，缺项不要用旧成绩填补。
先查 --describe。若输出 case_set，按 docs/guides/legacy-tests.md 取证并在提交和环境声明该值。
historical_backfill 为 true 时须补交 S4。替换 team 上已达标的版本也须交 S4，同一用例版本的均值不能降低。
首次用 --init 并明确传入 --route，已有 submission 就在原目录更新，可用 --templates 获取草稿。仅转入填好的材料。
按证据选择 S1 到 S4，状态与阻塞分开填写。
口径变化导致无法补交时，在 PR 写明差异和证据，申请人工核对，不降级绕过。
提炼优化原理、实际案例、失败与局限、下一步，证据不足时明确说明。
执行 --seal 后运行 python -B scripts/stages/submit.py <算子名>，生成或读取 reports/local/<算子名>/pr.md，并按最新 team 规则检查。
按 docs/guides/examples.md 的「问题反馈」补齐生成的正文。核对同路线遗留问题，逐条写明现象、证据、尝试和所需支持。保存后重跑入口，正文文件不入库。
检查通过后打开 reports/local/<算子名>/report.md 和同目录的 overview.svg，核对主指标、覆盖、目标差距和极值用例。
短备注由 summary、blocker、next 自动提炼。修订源字段后重跑自检，不手绘、不提交预览文件，不另填一份备注。
在授权范围内提交并推送 submit/ 分支，再用同一入口加 --publish。个人 Fork 加 --head OWNER:BRANCH，草稿授权加 --draft。
跟进审核回执。正文没填时用 --pr <编号> 核对并更新原 PR，材料错误在同一分支修正。实测未达线时按真实证据和阶段处理。原 24 项补交不计新增达标。
返回 PR、审核结果、合并提交号、逐例报告及版本图链接和待办。没有合并或尚未发布时说明进展。
```

## 已收到退回通知

```text
查看团队仓 PR <编号> 最新检查摘要及机器人留言，核对失败的提交号。
检查原分支和 team 的最新变化，说明缺项与实际修复办法。
运行 python -B scripts/stages/submit.py <算子名> --pr <编号>，确认本地 pr.md 与原 PR 对应。
正文字段修好后用同一命令加 --publish。材料修好后推回同一分支。保留原有草稿或正式状态，不强推。
沿用原任务设备和资料授权。缺少真实证据时列明缺项，不编造记录。
重新自检后跟进最新提交的审核结果，报告状态、版本和下一步。
```

**交接时检查**　是否说清本轮实际测了哪些用例、最弱的用例是什么、成绩是否可比较、哪个版本能复现、还有哪些问题。报告生成或合并成功后仍需单独确认正式验收。
