# 75 算子分阶段提交规则

本页的采样与计分用于开发提交。验收测试、正式复测和豁免评估遵守[统一执行口径](../acceptance/README.md)，性能使用预热后至少三次的中位数。两个阶段的原始数据与结论分开保存。

[组员提交步骤](../../CONTRIBUTING.md) · [Agent 任务卡](agent-task.md) · [团队进度](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/README.md) · [自动审核](../../.github/workflows/operator-stage.yml)

每个算子在 `operators/<算子名>/submission/` 保存一份当前快照。可以在同一 PR 中逐步补充，合并后由 Git 保存版本。后续提交从最新 `team` 开始，先查同算子的在途改动。保留旧交付包和旧实验，不手工追加历史版本表或改写总表。

## 1. 查看本算子的规则

仓库根目录执行，使用 Python 3.10+ 标准库。将 `AddFwdOp` 换成分配给你的完整算子名。

```bash
python -B scripts/stages/check.py --list
python -B scripts/stages/check.py AddFwdOp --describe
python -B scripts/stages/check.py AmaxFwdOp --describe --case long-seq-bfloat16
```

`--describe` 给出团队当前用例和开发计时口径。追加 `--case <用例ID>` 可查单例参数、输入种子和计量。本地自检、PR 审核和正式验收使用同一套用例。`--describe --historical` 可追溯切换前的用例定义。若发现规则或用例有误，附上原始证据交维护者核对。 [75 算子主指标和目标](catalog.md) · [旧交付测试](legacy-tests.md)

两项算子的提交名与昇腾 runner 注册名不同。目录、`submission.json`、提交的逐例记录和审核命令使用左列。调用 runner 时用右列，输入种子按右列名称生成，保留 `--describe` 查询到的种子。

| 提交算子名 | 运行注册名 `runner_op` |
|---|---|
| `DSADenseFwdOp` | `DSADecodeWithKVCacheFwdOp` |
| `FP8QuantPerTokenGroupFwdOp` | `FP8QuantFwdOp` |

已核实的 28 项使用登记的旧交付用例，两个 FusedMoE 的旧记录与现行用例一致，其余 45 项使用现行团队用例。旧归档缺项继续保留。历史报告按提交时的用例数和口径追溯。`MLADenseBwdOp` 与 `MLAVarlenBwdOp` 运行前须确认后端已实现对应入口。 [团队用例来源](legacy-cutover.md)

## 2. 选择阶段和状态

每个阶段均需 `submission.json` 与实际实现。表中的条件按阶段递增。

| `stage` | 本阶段需要的证据 |
|---|---|
| S1 `migration` | 已有迁移代码。可无实测、无经验 |
| S2 `correctness` | `environment.json` 和 `results.jsonl`，至少一例 `verified`、`measured` 或 `failed`。只有跳过或未测记录时留在 S1 |
| S3 `optimization` | 至少一例已验证且有可复核的性能实测。可仅覆盖部分用例或尚未达标 |
| S4 `candidate` | 当前开发用例全部正确且可计分，主指标等权平均达到目标。必须另有 `candidate/README.md` 与 `experience.md` |
| S5 `accepted` | 用同一版用例提交正式精度、性能和设备证据，由维护者确认验收 |

`status` 单独填写。正常推进用 `active`，等待审核用 `review`，遇阻用 `blocked` 并填写 `blocker`，其他状态将 `blocker` 留为空字符串。例如一个已测 5 例、还在等卡的算子可以是 S3 且 `blocked`。

### 历史达标算子补交

`--describe` 输出的 `historical_backfill: true` 表示该算子在[原 24 项名单](../../scripts/stages/check.py)中。即使之前已合并 S1 或 S3，再补交也须满足 S4。其余 51 项允许按实际进度提交。

**所有算子都保护已达标版本。** 审核从 `team` 的逐例记录重算全量均值。已达标算子的后续提交须满足 S4。两次使用同一用例版本时，均值不能降低。例如目标 90%，原版 91%，新版 90.5% 仍会退回。换路线须重新实测。换用例版本时保留各自的报告，按新版本独立判定是否达标。

**已合并 S1 的补交示例**　每个算子从最新 `team` 单独开一个 PR。复用已有实现、经验和复现说明，勿重复初始化。把下例算子名换成自己的。

```bash
op=DSADenseFwdOp
git fetch https://github.com/Teeeio/advanced_compiler_agent.git team
git switch --no-track -c "submit/$op-s4" FETCH_HEAD
python -B scripts/stages/check.py "$op" --describe
python -B scripts/stages/check.py "$op" --seal
```

1. 保存测前输出的 `candidate_sha256`。按本页第 4 节用同一实现跑全部用例。已有记录必须能证明当时的实现和测试口径一致，无法核实时重测。
2. [导入官方运行记录](import-run.md)，补齐 `environment.json` 和 `results.jsonl`。每例写明输入、Verify 全部输出及采样明细。核对 `artifact_sha256` 与实测实现一致。
3. 全量正确且均值达标后，更新 `experience.md` 和 `candidate/README.md`。将 `submission.json` 改为 `stage=candidate`、`status=review`，清空 `blocker`，更新本轮摘要和下一步。

```bash
python -B scripts/stages/check.py "$op" --seal
python -B scripts/stages/submit.py "$op"
```

补齐生成的 `pr.md`，按[发布步骤](../../CONTRIBUTING.md)重跑入口自检并发布。只提交本算子的 `submission/`，目标为 `Teeeio/advanced_compiler_agent:team`。云端以审核时的团队版本为准。

**测试口径变化时**，若历史成绩无法按现标准复现，保留真实阶段，填 `status=blocked` 和 `blocker`。在 PR 列出新旧指标、用例或计时差异，附原始证据、当前缺口和补测计划，请维护者核对。自动审核仍会拦截。维护者确认本阶段材料有效，记录本次提交 SHA、依据和结论后，才可人工例外处理。例外不算达标，不得覆盖已达标版本。

## 3. 准备材料

```text
operators/<算子名>/submission/
├── submission.json           责任人、路线、阶段、状态、摘要和下一步
├── candidate/                本轮实际实现，可含子目录
│   ├── …                     源文件及必要的配套文件
│   └── README.md             S4 必填，说明如何复现
├── environment.json          S2 起必填
├── results.jsonl             S2 起必填，每行一个当前开发用例
└── experience.md             S4 必填，早期可先写已有观察
```

**首次提交**用 `--init` 创建空的 `candidate/` 和 `submission.json`，另在 `reports/local/<算子名>/` 生成[四份草稿](../../templates/README.md)。已有目录直接更新，可用 `--templates` 单独生成草稿。放入实际源码并补齐 `summary` 与 `next` 后再自检。所有文本用 UTF-8、LF。示例署名须替换为本人。以下为新路线，原路线补交用 `--route AscendNPU-IR`，参见[实例与报告](examples.md)。

```bash
python -B scripts/stages/check.py AddFwdOp --init --owner your-github-name --route OpenTileIR
```

- `submission.json` 中 `operator` 与目录名一致，`owner` 使用稳定的组内署名。`summary` 写本轮改动与当前证据，`next` 写下一次可执行的检查。`route` 取 `OpenTileIR` 或 `AscendNPU-IR`。优先 OpenTileIR，原路线已有同口径 70% 及以上成绩时可继续。更换路线或实现后须用新版证据。
- `--describe` 输出 `case_set` 时，在 `submission.json` 和实测用的 `environment.json` 中填写相同值。`--templates` 按当前版本生成草稿。已经开启的 PR 可以在原 PR 更新版本和证据。
- `candidate/` 至少含一份 `.py`、`.cpp`、`.cc`、`.c`、`.cce` 或 `.mlir` 源码。配套文件可用 `.h`、`.hpp`、`.td`、`.inc`、`.json`、`.md`。AmaxFwdOp、FusedMoEExpertsFwdOp、FusedMoEFwdOp 分别保留 `amax.py`、`fused_routed_expert.py`、`fused_moe.py` 入口。不要提交缓存、二进制包、私有依赖或未获授权的源码。
- `candidate/README.md` 写清依赖版本、如何加载候选、运行命令、用例范围、计时口径和已知限制。给出可复现的相对路径或公开版本。敏感信息留在本地。

### 记录实测版本

**运行前**先在 S1 准备好将要测试的实现，在本地执行 `--seal`，记下 `submission.json` 中的 `candidate_sha256`。多文件实现按候选路径与文件内容共同计算，Markdown 说明不参与。无需先提一个 S1 PR。确认实际导入的文件就是本轮候选，将该指纹随测量写入 `environment.json` 的 `artifact_sha256`。已有实测须追溯原始代码和运行环境，不能将现有候选的指纹冒充为旧测量指纹。

**已有旧版记录**时，先确认原版本已由 Git 保存或另有备份。将旧版环境和结果一起移出本轮工作副本的提交目录，再准备新候选。不要把旧测量留在新实现的提交包中。仅修改文字说明且实现与测量均未变时，可保留原记录。

**运行后**补齐环境和逐例记录，再填写实际阶段并检查。`--seal` 计算实现摘要和结果文件的 `results_sha256`，不改原始测量或环境中的实测指纹。提交入口生成本地正文并检查材料。

```bash
python -B scripts/stages/check.py AddFwdOp --seal
python -B scripts/stages/submit.py AddFwdOp
```

## 4. 逐例记录与环境

TileOPs runner 的正确性记录在用例、种子和输出校验范围一致时可导入。性能记录还须符合当前开发计时协议。按本次实测填写模板，保留原始证据。 [导入指南](import-run.md) · [旧交付测试](legacy-tests.md) · [Amax 环境实例](../../operators/AmaxFwdOp/submission/environment.json) · [逐例实例](../../operators/AmaxFwdOp/submission/results.jsonl) · [提交元信息](../../operators/AmaxFwdOp/submission/submission.json)

| 用例状态 | `results.jsonl` 中保留的内容 |
|---|---|
| 全部状态 | `op`、`case_id`、`params` 和 `status`。参数保留当前用例的 shape、dtype 和其他取值。每个 ID 只出现一次 |
| `verified` | 输入 `seed` 和官方 Verify 的 `correctness`。核对实际检查输出数、总输出数、未检查原因和误差。多输出须逐项核实 |
| `measured` | 正确性记录，加 `backend`、`samples_ms`、每次采样的 `records`、`latency_ms`、`flops`、`declared_bytes`、`mfu_pct`、`mbu_pct`。耗时用毫秒，百分数写 90 而非 0.9 |
| `failed`、`skipped`、`unmeasured` | `reason` 说明错误、跳过或未测原因，不填计时样本。保留失败项，不用零补齐 |

一个模型可能有多种 shape、dtype 和执行场景。报告按模型或场景组织，每个用例单列。未提交的用例由报告列为未提交，完整实测后才计算整算子均值。

**动态流量特例**　`FusedMoESharedExpertFwdOp` 每条 `measured` 记录还需给出该输入实际路由的活跃专家数 `active_experts`，取值为整数。按 `--describe` 中的用例参数核对范围和 `declared_bytes = fixed_bytes + active_experts × bytes_per_expert`。不要从成绩反推活跃专家数。另两个 FusedMoE 算子仍使用各自的冻结用例。

`environment.json` 记录真实的 `device`、`protocol`、运行源码 `source_sha256` 和候选 `artifact_sha256`。`selected` 列出本轮的 `[算子名, 用例 ID]` 对。旧交付测试按 `--describe` 的 `development_protocol` 和 `peaks` 设置采样及峰值，记录实际软件版本。其余算子的性能开发实测按下表执行。

| 项目 | 当前开发口径 |
|---|---|
| 系统与工具链 | Ascend950PR_9579，CANN、RUNTIME、COMPILER、TOOLKIT、OPP 均为 9.2.0，记录实际 DRIVER |
| 软件 | Python 3.12.9 完整版本串、TileLang 0.1.15、torch 2.13.0+cpu、torch_npu 2.13.0.rc1 |
| 计时 | `metric=mean_device_busy_union_ms`，按设备忙碌时间区间并集计算。`flush_bytes=1073741824`。官方协议预热 3 次、采样 15 次。仅 FusedMoEExpertsFwdOp 和 FusedMoEFwdOp 另兼容预热 2 次、采样 5 次的原开发协议 |
| 峰值 | `mbu_peak=1.6e12` 字节/秒。`mfu_peak` 查 `--describe` 的 `peaks.mfu`，默认 `378.4704e12` FLOP/秒。`FP8LightningIndexerFwdOp` 使用 950PR_9579 的 FP8 Cube 标称峰值 `756e12` FLOP/秒。 |

每例按 `--describe` 的开发计时协议归约采样耗时，换成秒再计算百分比。访存型看 `MBU = 声明字节数 ÷ 耗时秒数 ÷ 带宽峰值 × 100`。计算受限型看 `MFU = 操作量 ÷ 耗时秒数 ÷ 算力峰值 × 100`。所有当前用例按主指标等权平均。模型均值只供定位，单例达标数不决定整算子结论。若缺少冻结算量，保留能核实的阶段证据，交维护者补充依据后再申请 S4。

`FP8LightningIndexerFwdOp` 的参考实现按 FP8 Cube 执行。报告按 28 Cube 档位的标称峰值重算 #181 的 18 例，原始采样和原提交内的旧分母保留供追溯。其他算子按实际矩阵乘入口的精度核对峰值，不能只按算子名或缓存类型选峰值。 [#181 原始数据](https://github.com/Teeeio/advanced_compiler_agent/tree/afae6b9d5a19f4fcd0d9ac793513d4dbab8b4c5f/operators/FP8LightningIndexerFwdOp/submission) · [华为 950PR 技术规格](https://www.hiascend.com/zh/hardware/processor)

## 5. 经验与回执

`experience.md` 按以下四个 Markdown 标题写实质内容，至少引用一个本算子的真实 `case_id`。参考 [FusedMoEExperts 的经验](../../operators/FusedMoEExpertsFwdOp/submission/experience.md)。

| 标题 | 回答的问题 |
|---|---|
| `## 优化原理` | 瓶颈依据是什么，改了哪条计算或搬运路径 |
| `## 实测结果` | 哪些用例测过，有无同条件基线，观察到什么变化 |
| `## 局限与回退` | 哪些形状收益小或出现回退，哪些条件尚未确认 |
| `## 下一步` | 哪一组用例、哪项变量最值得再测，如何判定是否保留 |

提交 Agent 归纳经验，合并后的脚本按证据生成阶段摘要、最低用例、目标差距和逐例报告。真实运行、正式验收、豁免与生产库准入须另行核实。按[提交步骤](../../CONTRIBUTING.md)发布，按[评审清单](review.md)跟进回执。
