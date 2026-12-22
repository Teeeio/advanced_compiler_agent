# 950PR 历史证据核对

[台账快照](../../../scripts/verification/ledger/data/) 对应上游 `2af1579608ac`。[逐例核对表](history-audit.csv) 列出 108 条主计时空值。本次没有可直接回填的有效耗时。保留原始台账、验收结论与空值。

- 89 条由规格展开。交付包的 `perf.json` 和 `perf_records.jsonl` 没有用例 ID，不能将汇总耗时分摊到各行。需找回同版本逐例记录或重新测量。
- 10 条由 GQAPaged 拒绝，其中 softcap 1 条、FP8 分页缓存 9 条。补齐对应路径后先核对精度再计时。
- 2 条 FFTC2C 走参考回退，7 条 GDN 的 float64 参考受限。CSV 的 observed 列单列原始 Event 和连续发射耗时，仅供定位。

## 逐算子证据

| 算子与计时来源 | 缺值 | 原因 | GPU 字段相同 | 字段有差异 | GPU 无同名项 |
|---|---:|---|---:|---:|---:|
| [DeltaNetChunkFwdOp](../../../operators/DeltaNetChunkFwdOp/perf/perf.json) | 9 | 规格候选 | 0 | 9 | 0 |
| [FFTC2CFwdOp](../../../operators/FFTC2CFwdOp/perf/per_case.json) | 2 | 参考回退 | 2 | 0 | 0 |
| [GDNFwdOp](../../../operators/GDNFwdOp/perf/per_case.json) | 7 | 未验证 | 0 | 6 | 1 |
| [GQAPagedFwdOp](../../../operators/GQAPagedFwdOp/perf/perf.json) | 10 | 内核拒绝 | 0 | 10 | 0 |
| [GQAVarlenFwdOp](../../../operators/GQAVarlenFwdOp/perf/perf.json) | 39 | 规格候选 | 39 | 0 | 0 |
| [MLAKVCacheWriteFwdOp](../../../operators/MLAKVCacheWriteFwdOp/perf/perf.json) | 6 | 规格候选 | 4 | 2 | 0 |
| [MLAPagedFwdOp](../../../operators/MLAPagedFwdOp/perf/perf.json) | 6 | 规格候选 | 0 | 6 | 0 |
| [Mamba2FwdOp](../../../operators/Mamba2FwdOp/perf/perf.json) | 8 | 规格候选 | 8 | 0 | 0 |
| [MergeAttentionStatesFwdOp](../../../operators/MergeAttentionStatesFwdOp/perf/perf.json) | 5 | 规格候选 | 0 | 5 | 0 |
| [NSAVarlenFwdOp](../../../operators/NSAVarlenFwdOp/perf/perf.json) | 4 | 规格候选 | 0 | 4 | 0 |
| [SelectiveScanFwdOp](../../../operators/SelectiveScanFwdOp/perf/perf.json) | 9 | 规格候选 | 0 | 9 | 0 |
| [TopKSelectFwdOp](../../../operators/TopKSelectFwdOp/perf/perf.json) | 3 | 规格候选 | 0 | 3 | 0 |

## 用例身份与复测准备

按仓库内 [昇腾](../../../TileOPs-ascend950/src/tileops/manifest/workload.py) 和 [GPU](../../../TileOPs/src/tileops/manifest/_workload.py) 的实例化程序分别展开规格。GQAVarlen 有 5 个 FP8 候选的台账名少了输出类型后缀 `-bfloat16`。CSV 保留旧名和完整 ID，复测使用 manifest_case。

同名且构造参数、张量名称、形状和类型一致的有 53 例。另有 54 例字段有差异，可能涉及重命名或默认值，按 differences 列核对。GPU 无同名项 1 例（`GDNFwdOp/q35-397b-tp8-4x2048-float16`），须先确认参考版本。未比对实际输入内容、数值精度或性能。source 采用仓库相对路径，# 后为 JSON Pointer。

## 正确性为零例的两份清单

- [KDAFwdOp](../../../operators/KDAFwdOp/MANIFEST.yaml) 的正确性清单为 `pass=false`、`cases=0`。
  迁移时的[测试记录](../../../operators/KDAFwdOp/tests/result.json) 为 `not_run`，[精度记录](../../../operators/KDAFwdOp/precision/result.json) 为 `not_run`。旧仓 `95b02f759b58` 的 82/82 不能转入。按[测试说明](../../../operators/KDAFwdOp/tests/README.md)重新验证输出和 FP32 末状态。
- [FusedMoESharedExpertFwdOp](../../../operators/FusedMoESharedExpertFwdOp/MANIFEST.yaml) 的正确性清单为 `pass=true`、`cases=0`。
  清单详情提到迁移前 13 例失败、1 例通过。[测试说明](../../../operators/FusedMoESharedExpertFwdOp/tests/README.md) 标明拷入后未执行。[性能日志](../../../operators/FusedMoESharedExpertFwdOp/perf/perf_records.jsonl) 中有 23 个用例标记 `l0_pass=true`，[精度记录](../../../operators/FusedMoESharedExpertFwdOp/precision/result.json) 仅覆盖 `glm45-t1-bfloat16` 的 3 次取数。暂不确认正确性通过。按[交付仓测试](../../../TileOPs-ascend950/tests/ops/test_fused_moe_shared_expert.py)补齐共享和路由输出的逐例结果。
  另据[性能汇总](../../../operators/FusedMoESharedExpertFwdOp/perf/perf.json)，两版总耗时 304830 和 179824 µs 的比值约为 1.695 倍。原文 `1695.157×` 与结构化字段冲突。

在仓库根目录运行 `python scripts/verification/study/audit_history.py --check` 复核两份文件。去掉 `--check` 重新生成。仅依赖 Python 和 PyYAML，无需设备。
