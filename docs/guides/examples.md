# 算子提交与报告示例

**补交已达标算子，先看 #38。优化到一半或正在等卡，先看 #42。** 点开「提交材料」看组员交了什么，再看同一版的「逐例报告」。只提交 `submission/`，报告由系统生成。

| 场景 | PR 与审核回执 | 提交材料 | 逐例报告 |
|---|---|---|---|
| S4 候选，补齐经验 | [#38](https://github.com/Teeeio/advanced_compiler_agent/pull/38) | [FusedMoEExpertsFwdOp](https://github.com/Teeeio/advanced_compiler_agent/tree/469ec2081540bbf1e011d36484a41c6e691820f7/operators/FusedMoEExpertsFwdOp/submission) | [11/11 例 · 平均 MBU 91.166%](https://github.com/Teeeio/advanced_compiler_agent/blob/f6f63aea6af50a342df23439e586947be6521e0b/reports/operators/FusedMoEExpertsFwdOp.md) |
| S3 阻塞，补齐环境 | [#42](https://github.com/Teeeio/advanced_compiler_agent/pull/42) | [AmaxFwdOp](https://github.com/Teeeio/advanced_compiler_agent/tree/4c3aa7c88328a6d37fd1e8d9b4ab76e8753ac4e9/operators/AmaxFwdOp/submission) | [5/5 例 · 平均 MBU 76.216%](https://github.com/Teeeio/advanced_compiler_agent/blob/f6f63aea6af50a342df23439e586947be6521e0b/reports/operators/AmaxFwdOp.md) |
| S4 候选，刚过目标 | [#40](https://github.com/Teeeio/advanced_compiler_agent/pull/40) | [FusedMoEFwdOp](https://github.com/Teeeio/advanced_compiler_agent/tree/ded0fb14e8f645bb58d7c6d011599746447d7eb2/operators/FusedMoEFwdOp/submission) | [12/12 例 · 平均 MBU 90.103%](https://github.com/Teeeio/advanced_compiler_agent/blob/f6f63aea6af50a342df23439e586947be6521e0b/reports/operators/FusedMoEFwdOp.md) |

三份均为 AscendNPU-IR 开发实测。S4 仍待正式验收。新测按 [预热 3 次、采样 15 次](stages.md) 取证。仅表中两个 MoE 算子兼容原开发协议的预热 2 次、采样 5 次。请用自己的代码、环境、指纹和原始样本。

## 可视化报告

以 [TopKTopPMaskFwdOp #153](https://github.com/Teeeio/advanced_compiler_agent/pull/153) 为例。在仓库根目录运行以下命令，预览当前检出版本，无需用卡。

```bash
python -B scripts/stages/check.py TopKTopPMaskFwdOp --preview
```

打开 `reports/local/TopKTopPMaskFwdOp/report.md` 和同目录的 `overview.svg`。[提交入口](../../CONTRIBUTING.md#4-用同一个入口生成正文自检和发布)自检通过后也会生成这两个文件。无需手工画图、提交预览文件或在 PR 正文新增字段。

| 核对项 | [#153 的提交材料](https://github.com/Teeeio/advanced_compiler_agent/tree/159102906e5dbba57636b03c8d7bcf4767632bbf/operators/TopKTopPMaskFwdOp/submission) |
|---|---|
| 负责人和版本 | wangsicheng · AscendNPU-IR · S3 · 阻塞 |
| 主指标 | 8/8 例正确且已测，等权平均 MBU 51.148%，距 90% 还差 38.852 个百分点 |
| 最好与最差 | `llama-8b-b256-bfloat16` 为 84.168%，`llama-8b-b1-bfloat16` 为 4.920% |
| 摘要与下一步 | 大批量宽分块，单行短列表直接加权选择。小批量读写仍慢，先复核纯读写并验证 B17 混合 k 分组方案 |

图中横条对照主指标目标线，单例高低只用于定位。超过 12 例时，总览图用色块覆盖全部用例，横条突出高低值和部分缺测项。完整明细见报告。允许提交 S1 的算子没有实测时显示缺测，不补零，不推算全量均值。

短备注自动取自 `summary`、`blocker`、`next`。成员或 Agent 只需核对并修订源字段，再运行检查。合并后打开[最新逐例报告](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/operators/TopKTopPMaskFwdOp.md)，先对照合并提交号，避免将后续版本与上表混用。

## 如何读新回执

合并邮件中的 `Merged … into team` 表示代码已合入。机器人不再发成功评论。打开本次 Actions 运行的 Summary 查看中文摘要和报告。

- **旧代码补交**　[#71](https://github.com/Teeeio/advanced_compiler_agent/pull/71) 的 [TopKTopPMaskFwdOp 历史报告](https://github.com/Teeeio/advanced_compiler_agent/blob/d6060d69729dd87047b31b44d83a7b1820e76243/reports/operators/TopKTopPMaskFwdOp.md)区分了第 8 轮历史 MBU 和当时待复验的 8 例。未测不算失败，旧成绩不参与本轮达标判定。
- **审核未通过**　例如 Amax 缺少 `environment.json`，评论会说明缺少实测环境，提示从本次运行导出设备、工具链、计时协议、用例清单和实测源码指纹。修正后用 `python -B scripts/stages/submit.py AmaxFwdOp --pr <编号>` 核对，再推回原 PR 分支。
- **正文没填**　问题反馈仍是模板占位时补齐本地 `pr.md`，复查通过后更新原 PR 正文。**实测未达标**时对照回执所列成绩与目标继续优化，或在规则允许时提交真实阶段。

## 从一条记录读懂整份报告

在仓库根目录运行以下命令，查看当前检出版本的 Amax 用例和本地报告，无需用卡。

```bash
python -B scripts/stages/check.py AmaxFwdOp --describe --case long-seq-bfloat16
python -B scripts/stages/check.py AmaxFwdOp --preview
```

以 #42 的 [原始记录第一行](https://github.com/Teeeio/advanced_compiler_agent/blob/4c3aa7c88328a6d37fd1e8d9b4ab76e8753ac4e9/operators/AmaxFwdOp/submission/results.jsonl#L1) 为例。

| 对照项 | `long-seq-bfloat16` |
|---|---|
| 输入与输出 | BF16 输入 `64 × 32768`，沿最后一维求最大值，输出 `64` 个 BF16 值 |
| 正确性与计时 | 最大绝对误差 0。实现 `issue24` 的 15 个样本平均约 0.00470947 ms，报告显示 4.709 μs |
| 单例差值 | 按声明流量计算，`4,194,432 B ÷ 0.0000047094667 s ÷ 1.6×10¹² B/s × 100%` 得 MBU 55.665%。减去目标 90%，得到 **−34.335 个百分点** |
| 整个算子 | 5 个官方用例等权平均 MBU 76.216%，还差 **13.784 个百分点**。只测这一例时不能报全量均值 |

同一模型的不同 shape、dtype 或场景分别保留 `case_id`。模型分组只用于定位瓶颈。看 [Amax 的经验](https://github.com/Teeeio/advanced_compiler_agent/blob/4c3aa7c88328a6d37fd1e8d9b4ab76e8753ac4e9/operators/AmaxFwdOp/submission/experience.md) 了解为什么保留原版。

## 从 S1 到 S4，材料如何变化

| 手上有什么 | 实际填写的阶段 | 交哪些文件 |
|---|---|---|
| 刚写好实现，还没用卡 | S1 · `migration` | `submission.json` 和 `candidate/` 里的实现 |
| 有一次真实正确性测试，哪怕失败 | S2 · `correctness` | 再交 `environment.json`、`results.jsonl`。失败行写 `failed` 和实际原因，留空计时 |
| 只测了一部分，或均值还差一点 | S3 · `optimization` | 至少一例有正确性和可复算计时。像 #42 一样写出卡点和下一步 |
| 所有官方用例都正确且有计时，平均达到目标 | S4 · `candidate` | 额外提交 [复现步骤](https://github.com/Teeeio/advanced_compiler_agent/blob/469ec2081540bbf1e011d36484a41c6e691820f7/operators/FusedMoEExpertsFwdOp/submission/candidate/README.md) 与 [四段经验](https://github.com/Teeeio/advanced_compiler_agent/blob/469ec2081540bbf1e011d36484a41c6e691820f7/operators/FusedMoEExpertsFwdOp/submission/experience.md) |

**例如只做了正确性验证**，该行填 `verified`，附实际的种子和全部输出检查结果，不填耗时。交付时按真实阶段填 `stage`，有阻塞另填 `status=blocked` 与 `blocker`。[空白材料与填写说明](../../templates/README.md)

## 问题反馈

每个算子 PR 正文保留且仅保留一个 `## 问题反馈`。下方示例按 [TopKMask #137 的实测](https://github.com/Teeeio/advanced_compiler_agent/blob/47311540ef5dae4427ce1f9560f034321bc7f664/operators/TopKMaskFwdOp/submission/results.jsonl#L8)和[经验](https://github.com/Teeeio/advanced_compiler_agent/blob/47311540ef5dae4427ce1f9560f034321bc7f664/operators/TopKMaskFwdOp/submission/experience.md#L13-L17)整理。将生成的 `pr.md` 中的占位行替换为自己的证据，保持以下格式。

```text
## 问题反馈

- 分桶统计 | 已复现 | gpt2-b17-mixed-float16 | 混合大 k 行回退到整行二分，该例 MBU 1.72% | 去除键工作区后 9 例平均 MBU 从 10.56% 升至 12.00%，仍需多次扫描 | 试验分桶计数，比较扫描次数并检查 9 例掩码逐位一致
```

每行用半角 `|` 分成六列。每个主题一行，最多五行。到下一个二级标题或正文结束为止，只写这些列表行，不加表格、链接或代码。

1. **主题**选一项。整块搬运、流水同步、向量转换、分桶统计、归约、片上容量、启动开销、并行调度、计算受限、验收口径、环境、正确性、其他。
2. **证据状态**选 `已复现` 或 `待验证`。前者指有记录支持的现象，建议方案的收益仍须验证。尚未定位时可选「其他」和「待验证」。
3. **范围**写一个代表性的官方 `case_id`，整项问题写 `算子级`。运行 `python -B scripts/stages/check.py <算子名> --describe` 查用例。
4. **现象及证据、已试及结果、所需支持或下一步**各用 4 至 160 字的单行纯文本，不用提及符号、尖括号或反引号。给出可核对的数值或错误现象，说明已做的对照及结果。未尝试时写原因。原始记录留在提交材料中。

每次提交列全当前路线仍存在的问题。没有遗留时标题下只写 `- 暂无`。若状态为 `blocked`、存在失败用例或 S3 尚未全量达标，必须给出具体问题。例如等待设备且尚无实测时可以这样写。

```text
## 问题反馈

- 环境 | 待验证 | 算子级 | 没有可用的独占卡位，本轮尚未计时 | 已核对依赖，缺少可用设备，未做性能对照 | 申请稳定的 950PR 时段，先验证最小用例
```

保存 `pr.md` 后重跑 `python -B scripts/stages/submit.py <算子名>`。仍在审核的 PR 加 `--pr <编号>` 核对原正文，按[提交步骤](../../CONTRIBUTING.md)发布更新。下一次交同一路线时核对尚未解决的问题。

## 两种 PR 的进度写法

以下演示标题和「本轮进度」如何对应实际证据。入口从提交材料生成正文初稿，核对初稿后补齐「问题反馈」。

### [S4] FusedMoEExpertsFwdOp · 11 例平均 MBU 91.166%

- wuzhipeng · AscendNPU-IR · `candidate` / `review`
- 按每个专家接收的行数分桶，复用输入并融合下投影和加权归约。11/11 例正确且已测，平均 MBU 高于目标 1.166 个百分点。
- 仍有 4 例低于 90%，其中 `qwen3-235b-prefill-float16` 为 73.929%。下一轮重点复核预填充和非均匀路由，确认独占与锁频条件。
- 材料见 `operators/FusedMoEExpertsFwdOp/submission/`。复现步骤见 `candidate/README.md`，分桶思路与局限见 `experience.md`。

### [S3] AmaxFwdOp · 5 例已测 · 等待稳定卡位

- wuzhipeng · AscendNPU-IR · `optimization` / `blocked`
- R56 复测 R55 实现，5/5 例正确且已测，平均 MBU 76.216%，距目标还差 13.784 个百分点。合并写回尚无稳定收益，保留原版。
- 等待空闲稳定的 950PR，独占和锁频待确认。先对比长序列 BF16 的并行分块，再测三维 FP16。
- 实现和复现步骤见 `operators/AmaxFwdOp/submission/candidate/`。同级的 `environment.json`、`results.jsonl` 和 `experience.md` 记录了环境、样本与回退。

## 首次建包与切换路线

Add 属于[原 24 项](stages.md#历史达标算子补交)。这里的 S1 是本地草稿。准备合入时须交 S4，用 `submit.py` 按最新团队规则自检。

首次补交原路线时，将下方算子名和署名换成自己的。命令从 S1 起步，配套草稿保存在 `reports/local/<算子名>/`，只将填好的材料放入 `operators/<算子名>/submission/`。

```bash
python -B scripts/stages/check.py AddFwdOp --init --owner your-github-name --route AscendNPU-IR
```

**OpenTileIR 填写示范，仅作演示。** 假设已写好 Add 广播实现，尚未上卡。首交时把上方命令的路线改为 `OpenTileIR`，运行一次。在 `candidate/` 放入实际实现，并按下表填写 `submission.json`。

| 字段 | 示例值 |
|---|---|
| `route` | `OpenTileIR` |
| `stage` / `status` | `migration` / `active` |
| `summary` | 已实现输入与通道偏置相加的广播路径，尚未验证正确性。 |
| `next` | 先验证 `cnn-feat-broadcast-bfloat16` 的广播维度和输出，再覆盖其余 11 例。 |

已有 `submission/` 时直接更新，按需运行 `python -B scripts/stages/check.py AddFwdOp --templates` 生成草稿。切换路线须重新取证，不能将旧成绩移到新路线。按 [分阶段规则](stages.md) 自检，再按 [提交步骤](../../CONTRIBUTING.md) 向 `team` 提 PR。使用 Agent 时可复制 [提交任务卡](agent-task.md)。
