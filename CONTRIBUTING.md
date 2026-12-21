# 如何提交一个优化结果

从本 Fork 的 `team` 分支开工。一次算子 PR 聚焦一个算子的一项假设，同时提交**实现、可复核的逐例数据、自动生成的报告和一条候选经验**。收益不足、回退或测量失败也可以交接。框架修复、公共计时器变更和文档维护单独提 PR。

[首次操作步骤](docs/guides/quickstart.md) · [Agent 规则](AGENTS.md) · [任务卡](docs/guides/agent-task.md) · [评审清单](docs/guides/review.md)

## 还没有独立复验结果

Add、RMSNorm、MinP 的 910B2C 试点可先提交[独立复验申请](scripts/verification/README.md)。用三个文件冻结候选、用例和待核实的经验。服务读取非草稿 PR，将机器观测和申报分列。申请不代替 950PR 的完整实验交付。[查看两轮结果](reports/verification/910b2c-pilot/README.md)。

## 先看一份完整示例

[MinPMaskFwdOp 示例 PR](https://github.com/Teeeio/advanced_compiler_agent/pull/1) · [五份实验文件](https://github.com/Teeeio/advanced_compiler_agent/tree/feat/op-MinPMaskFwdOp-replay/operators/MinPMaskFwdOp/experiments/20261210-minp-replay) · [原始交付包](operators/MinPMaskFwdOp/)

示例将两版已有内核和 240 个原始样本整理成一次历史复算。先看报告的加速比和逐例差距，再查 `results.jsonl` 与原始记录。汇总 MFU 从 1.349% 到 4.932%，离 90% 仍差 85.068 个百分点。经验保留为候选。

在独立目录检出示例后执行以下命令。只需 Python 3.10+ 和 PyYAML，无需 NPU。

```bash
git clone --filter=blob:none -b feat/op-MinPMaskFwdOp-replay https://github.com/Teeeio/advanced_compiler_agent.git minp-example
cd minp-example
python -m pip install PyYAML
dir="operators/MinPMaskFwdOp/experiments/20261210-minp-replay"
python scripts/replay_minp.py --check
python scripts/check_submission.py "$dir" --base origin/team
```

第一条检查从原始档案核对两版源码摘要、输入、采样次序、计时协议、统计值和两份导出文件。第二条检查实验文件与报告是否一致，并核对本次提交范围。示例的 `scripts/replay_minp.py` 专用于这批记录。其他算子需要按各自的测量协议核对来源。

## 1. 明确版本与范围

使用 `feat/op-<算子名>-<简述>` 分支，先核对 [GPU 用例](TileOPs/src/tileops/manifest/spec/)、[昇腾实现](TileOPs-ascend950/src/tileops/kernels/ascend/)和[验收口径](docs/acceptance/)。请将实际候选代码先提交在功能分支，取得可复测的提交号，再测量和提交实验文件。历史复算引用已测版本和保留的源码快照。不要用 GPU 参考提交号代替 NPU 基线。

## 2. 填写本轮实验

从[模板](templates/)复制四份输入，放入 `operators/<算子名>/experiments/<实验ID>/`。尖括号、示例形状及空值需按实替换。保留旧实验，原始记录可放在本轮目录的 `evidence/` 内。

| 文件 | 填写要点 |
|---|---|
| [experiment.yaml](templates/experiment.yaml) | 写明负责人、假设、版本、用例集合、正确性、精度和限制。路径相对于仓库根目录。`measurement` 表示本次测量，`historical_replay` 表示历史复算。 |
| [environment.json](templates/environment.json) | 一份实验使用同一环境和协议。记录硬件、软件版本、时钟、独占、预热、采样、峰值和字节口径。未证实锁频或独占填 `false`。 |
| [results.jsonl](templates/results.jsonl) | 每行一个用例。记录形状、类型、输入种子或摘要、等价操作数、字节数及两版原始耗时数组，单位统一为微秒。 |
| [experience.yaml](templates/experience.yaml) | 说明假设、做法、适用范围、观察、风险和复验步骤。状态为 `pending_validation`。 |
| `report.md` | 脚本生成。评审者从这里查证据，修正输入后重新生成。 |

只有同输入、同设备、同协议且输出已核对的样本才标 `paired`。每版至少 3 个正数，数量相同。`failed`、`skipped`、`unmeasured` 必须写 `reason`，没有测量时用空数组。保留这些用例，计算加速比时将其排除。回退但可比的用例仍计入汇总。

每例取各版样本中位数，整体加速比用两版中位数之和相除。MFU、MBU 用总操作量和总字节数按总耗时折算。报告使用[仓库分类线](docs/acceptance/performance.md)显示 950PR 的 MFU 差距。若原协议采用不同统计方法，请额外保留原报告并写明差异。

## 3. 生成、检查和提 PR

在仓库根目录设置 `dir` 为本次实验目录，`op` 为算子名。

```bash
python scripts/generate_report.py "$dir" &&
python scripts/check_submission.py "$dir" &&
python scripts/validation/check_manifest.py "$op" &&
python scripts/validation/generate_index.py --check
```

核对差异后，只暂存相关文件。以下流程假定 `origin` 指向团队仓，且已有推送授权。

```bash
git add -- "$dir"
git diff --cached --stat
git diff --cached --check
git commit -m "perf($op): record paired measurements and limitations"
git fetch origin team &&
python scripts/check_submission.py "$dir" --base origin/team &&
git push -u origin HEAD
```

在 GitHub 选择 `Teeeio/advanced_compiler_agent` 的 `team` 为目标分支，按 [PR 模板](.github/PULL_REQUEST_TEMPLATE.md)填写。仅有个人 Fork 写权限时，推送到自己的功能分支，评审目标保持不变。

## 4. 评审能确认什么

- `check_submission.py` 检查路径、必填信息、用例集合、数值和报告一致性。`--base` 额外检查已提交的五份文件、有无混入其他交付包或实验、有无改动总表。实现是否属于该算子仍需评审核实。
- 以实测源码、逐例输出、原始样本和设备记录为证。精度、性能、豁免和经验分别审核，未测项保留。Git 提交或合并不会自动改写 75 项清单结论。
- 本阶段只记录候选经验。正式复验、任务调度、自动更新台账和生产知识库准入尚未接入。
