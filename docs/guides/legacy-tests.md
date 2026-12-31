# 旧交付测试打包

开发复测从算子旧交付实际运行过的整套用例取定义。核对固定提交、原始测试入口、同一轮的完整逐例记录、参数和执行协议，再导出测试包。历史记录里的单个最好用例、汇总数字和零散优化实验不能单独确定整套用例。不同版本或计时协议的结果分开保存。

## 用法

在协作仓根目录执行。`--source` 指向含旧交付提交的 Git 工作副本。索引和打包读取 Git 对象，不运行算子。

```sh
python -B -X utf8 scripts/stages/legacy_suite.py --source /path/to/old-repo inventory
python -B -X utf8 scripts/stages/legacy_suite.py --source /path/to/old-repo pack RoPEFwdOp rope.zip
python -B -X utf8 scripts/stages/legacy_suite.py --source /path/to/old-repo pack SSDChunkCumsumFwdOp cumsum.zip
```

测试包内的 `README.md` 给出旧入口的运行命令和环境条件。`suite.json` 保存来源、用例 ID、参数、种子、计时定义与文件指纹。两套包都逐例核对了旧数据，并复算了等权均值。

| 已确定的测试包 | 范围 | 原始计时 |
|---|---|---|
| `rope-round11` | RoPE 的 7 个 Llama、GPT-J、Phi 用例，使用位置和 Q/K 输入 | 每例 5 次 msopprof Task Duration 取中位数 |
| `ssd-cumsum-event-03` | SSDChunkCumsum 的 5 个 Mamba2 用例，保留原始种子与两个输出 | 每例 15 次 NPU Event 全算子耗时取中位数 |

`inventory` 为全部 75 项列出旧仓当前快照中的原始证据与可能的运行入口，供核对。`frozen_suite` 为空表示还缺已核实的完整测试包。旧交付引用独立开发目录时，先找回实际运行的脚本和固定版本。

## 接入阶段审核

RoPE 旧版七个用例与当前清单无相同 ID，且计算入口不同。SSDChunkCumsum 五个用例的 ID 和参数均一致。后者的旧 NPU Event 成绩与设备忙时计时分别记录。

本工具导出待复测的原测试包，CI 当前仍按 `scripts/stages/cases.json` 核验。切换一个算子前，先核对同一候选上的完整正确性和逐例测量证据，并在审核与报告中明确用例版本。已合并结果按原用例版本保留，性能回退比较在相同用例和计时协议下进行。正式验收使用[团队验收口径](../acceptance/README.md)。
