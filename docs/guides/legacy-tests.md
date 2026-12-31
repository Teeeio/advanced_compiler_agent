# 旧交付开发测试

各算子的当前用例以 `--describe` 为准，开发自检、PR 审核和正式验收使用同一份定义。有 `case_set` 时按登记的版本选例。下表是本仓可导出的两套旧测试，表中的计时只用于对应开发协议。 [团队用例来源](legacy-cutover.md) · [正式验收要求](../acceptance/README.md)

| 当前 `case_set` | 用例范围 | 原始计时 |
|---|---|---|
| `rope-round11` | 7 个 Llama、GPT-J、Phi 用例，保留各例的位置、Q/K 参数和种子 `0`，其中 Phi 可只含 Q | 预热 1 次，每例 5 次 msopprof Task Duration 取中位数，无缓存刷新 |
| `ssd-cumsum-event-03` | 5 个 Mamba2 用例，保留原始种子和两个输出 | 预热 3 次，每例 15 次 `torch.npu.Event` 全算子耗时取中位数，每次 1 GiB 缓存刷新 |

RoPE 两版用例 ID 和计算入口不同。SSDChunkCumsum 两版的五个用例 ID 与参数相同，计时协议不同。两版性能分别保存。S4 对当前版本全部正确、可计分的用例按主指标等权平均。S5 使用同一版用例并按正式要求取证。RoPE 使用同输入的 GPU 参考核对 Q/K，Phi 单 Q 用例只核对 Q。 [团队验收口径](../acceptance/README.md)

## 提交

在协作仓根目录查询自己的算子。`--describe` 返回用例、参数、输入种子、计时协议和峰值。

```sh
python -B scripts/stages/check.py RoPEFwdOp --describe
python -B scripts/stages/check.py RoPEFwdOp --templates
```

在 `submission.json` 和 `environment.json` 中填写查询到的 `case_set`。使用候选实现运行旧交付测试入口，保留正确性、耗时采样和实际环境，按生成的 `results.jsonl` 草稿整理逐例结果。旧交付目录中的已有数字用于追溯。提交材料必须能把原始测量和当前候选的指纹对应起来，无法核实时重测。已开的 PR 可在原分支补充。TileOPs runner 的正确性记录可在输入、种子和输出校验范围一致时导入。性能实测还要求计时协议完全一致。普通提交和阶段要求见[分阶段提交规则](stages.md)。

## Amax 的 S3 正反序开发记录

`AmaxFwdOp` 的 `amax-a5-1217` 默认仍为预热 2 次、采样 15 次。仅 S3 可选用 `--describe` 返回的 `optional_s3_protocol`。正反序须使用同一版实现、环境、五例输入和种子，测全两序后一起提交。两个版本交替对照时，只导入本次提交的实现。

- 在 `environment.json` 填写 `case_reduce=mean_of_order_scores`、`orders=["forward","reverse"]`、`warmup=3`（每序）、`repeats=30`（每例合计）。每次计时前刷新 1 GiB，设备计时和峰值沿用默认协议。
- 每例一条记录。`records` 前 15 条写 `order=forward`，后 15 条写 `order=reverse`。逐项保留对应的 `samples_ms`，`latency_ms` 为 30 次均时。
- 每序用自己的 15 次均时换算 MFU 和 MBU，再等权平均两序指标，最后五例等权。不要只报较快的一序，也不要用 30 次总均时直接换算指标。

双轮数据只登记开发进度。S4、正式验收、输出布局要求和 90% 的 MBU 门槛均不变。

## 导出旧测试包

在协作仓根目录执行。`--source` 指向含旧交付提交的 Git 工作副本。索引和打包读取 Git 对象，不运行算子。

```sh
python -B -X utf8 scripts/stages/legacy_suite.py --source /path/to/old-repo inventory
python -B -X utf8 scripts/stages/legacy_suite.py --source /path/to/old-repo pack RoPEFwdOp rope.zip
python -B -X utf8 scripts/stages/legacy_suite.py --source /path/to/old-repo pack SSDChunkCumsumFwdOp cumsum.zip
```

测试包内的 `README.md` 给出旧入口的运行命令和环境条件。`suite.json` 保存来源、用例 ID、参数、种子、计时定义与文件指纹。两套包都逐例核对了旧数据，并复算了等权均值。

`inventory` 为全部 75 项列出原始证据线索和可能的运行入口。`frozen_suite` 标记可导出的测试包，当前用例以 `--describe` 查询为准。单个最好用例、汇总数字和零散实验用于定位旧交付。 [全仓核对表](../../scripts/stages/legacy_cutover_audit.json)
