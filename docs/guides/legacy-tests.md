# 旧交付开发测试

各算子的当前开发用例以 `--describe` 为准。有 `case_set` 时按登记的旧交付定义取证。开发口径的来源和核对进展见[全仓切换](legacy-cutover.md)。下表是本仓已提供导出包的两套旧测试。

| 当前 `case_set` | 用例范围 | 原始计时 |
|---|---|---|
| `rope-round11` | 7 个 Llama、GPT-J、Phi 用例，保留各例的位置、Q/K 参数和种子 `0`，其中 Phi 可只含 Q | 预热 1 次，每例 5 次 msopprof Task Duration 取中位数，无缓存刷新 |
| `ssd-cumsum-event-03` | 5 个 Mamba2 用例，保留原始种子和两个输出 | 预热 3 次，每例 15 次 `torch.npu.Event` 全算子耗时取中位数，每次 1 GiB 缓存刷新 |

RoPE 两版用例 ID 和计算入口不同。SSDChunkCumsum 两版的五个用例 ID 与参数相同，计时协议不同。两版性能分别保存。S4 对当前版本全部正确、可计分的用例按主指标等权平均。S5 按[团队验收口径](../acceptance/README.md)执行。

## 提交

在协作仓根目录查询自己的算子。`--describe` 返回用例、参数、输入种子、计时协议和峰值。

```sh
python -B scripts/stages/check.py RoPEFwdOp --describe
python -B scripts/stages/check.py RoPEFwdOp --templates
```

在 `submission.json` 和 `environment.json` 中填写查询到的 `case_set`。使用候选实现运行旧交付测试入口，保留正确性、耗时采样和实际环境，按生成的 `results.jsonl` 草稿整理逐例结果。旧交付目录中的已有数字用于追溯。提交材料必须能把原始测量和当前候选的指纹对应起来，无法核实时重测。已开的 PR 可在原分支补充。TileOPs runner 的正确性记录可在输入、种子和输出校验范围一致时导入。性能实测还要求计时协议完全一致。普通提交和阶段要求见[分阶段提交规则](stages.md)。

## 导出旧测试包

在协作仓根目录执行。`--source` 指向含旧交付提交的 Git 工作副本。索引和打包读取 Git 对象，不运行算子。

```sh
python -B -X utf8 scripts/stages/legacy_suite.py --source /path/to/old-repo inventory
python -B -X utf8 scripts/stages/legacy_suite.py --source /path/to/old-repo pack RoPEFwdOp rope.zip
python -B -X utf8 scripts/stages/legacy_suite.py --source /path/to/old-repo pack SSDChunkCumsumFwdOp cumsum.zip
```

测试包内的 `README.md` 给出旧入口的运行命令和环境条件。`suite.json` 保存来源、用例 ID、参数、种子、计时定义与文件指纹。两套包都逐例核对了旧数据，并复算了等权均值。

`inventory` 为全部 75 项列出原始证据线索和可能的运行入口。`frozen_suite` 为空的算子还缺经过核实的整套测试包。旧交付引用独立开发目录时，需找到实际运行的脚本和固定版本。单个最好用例、汇总数字和零散实验只能作为定位线索。
