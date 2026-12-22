# 本地复现算子台账

使用 Node.js 18 或更高版本，无需安装依赖或连接 NPU。以下 Bash 命令从仓库根目录执行。

在「复验队列」选择「选型变化」可查同源码两次复验结论不同的任务。「两次均保留同一候选」与「两次均保留基线」分别筛选一致结果。勾选「仅看每例最新复验」可排除旧轮次。计时后核验、实际执行器摘要和前次任务 ID 也随用例 CSV 导出。

```bash
cd scripts/verification/ledger
node --test test/api.test.cjs test/case-evidence.test.cjs
export LEDGER_HOME="$(mktemp -d)"
node server.cjs
```

打开终端显示的本地地址。从 `$LEDGER_HOME/access.json` 取本机只读或编辑访问码。重启时复用原目录可保留追加记录。仅查看静态数据时，执行 `node server.cjs --export "$LEDGER_HOME/ledger.html"`，用浏览器打开导出的文件。

## 数据范围

`data/` 是从[上游历史版本](https://github.com/xiaolv-667/advanced_compiler_agent/tree/2af1579608ac722e0ff2a75e0c239ae6b305c2b0)整理的公开样例。75 个算子共 804 条用例，包含规格展开的缺值项。负责人以示例组编号显示，飞书标记置空，已移除别名和内部备注。原清单申报、复验结果与正式验收分别核对。

## 私有运行文件

始终将 `LEDGER_HOME` 设在仓库外。不要提交访问码、人工跟进、任务券、回传结果和运行状态，包括 `access.json`、`records.jsonl`、`worker.json`、`claimed.json`、`inbox/` 与 `verification.json`。

本服务只负责接收复验结果和展示。配套[复验服务](../README.md)监听收件箱，校验后将队列和已发布事实写入 `verification.json`，缺少该文件时显示空队列。

复验队列顶部按任务统计，保留每次失败和补测。勾选「仅看每例最新复验」，只显示双种子协议下同一算子和用例最近完成的结果。未结束、已撤回以及早期单种子试点不参与这项统计。保留基线表示候选未持续胜出，正式验收仍看目标机结果。

在算子详情选择用例即可查看两组原始采样、中位耗时和来源 PR。CSV 保留历史目标差距、双种子复验和以下两类检查。空白表示没有可靠关联。静态 `--export` 只使用发布目录中的公开数据，不包含运行目录中的复验队列。

- `data/reference.json` 记录清单参考程序的单次对拍。`data/aliases.json` 保留 Engram 重复记录的原始归属。
- `data/diagnostics.json` 由 [diagnostics_report.py](../study/diagnostics_report.py) 从设备回执生成。独立诊断列分别显示双精度 FFT 和 FLA 的匹配数及检查总数。它们不提供性能结果，不参与选型、策略发布或 950PR 验收。
