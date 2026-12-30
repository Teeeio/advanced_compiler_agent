# 950PR 统一验收与复测

**2026-12-30 团队执行版** · 适用于 75 个算子，覆盖 AscendNPU-IR 和 OpenTileIR。组员和 Agent 在上卡前先读本页，再读下方四份原文。

> **团队修订优先。** 访存型以 **MBU** 判定，计算受限型以 **MFU** 判定。两项都要记录。附件中“只按 MFU 判定、MBU 仅作证据”的说法不适用于访存型。按[清单](../../scripts/stages/catalog.json)读取每个算子的主指标和目标，禁止测完挑更高的一项。其他测试要求沿用原文。

[正确性标准](02-验收口径/正确性标准.md) · [精度标准](02-验收口径/精度标准.md) · [性能标准](02-验收口径/性能标准.md) · [MFU 与 MBU 定义](02-验收口径/MFU口径.md)

原始包 `02-验收口径.zip` 的 SHA-256 为 `3447a3961698090e073c5015f667f38b5b69fa2cd01e8189c55f193198cbb87a`。四份文件按原内容保存。下文给出仓库路径、组内修订和执行顺序。

## 1. 先锁定本轮范围

```bash
python -B scripts/stages/check.py AddFwdOp --describe
python -B scripts/validation/acceptance.py AddFwdOp --template --output evidence.json
```

把 AddFwdOp 换成实际算子名。在隔离的复测目录保存证据，示例命令从仓库根执行。`--output` 只新建文件。准备空表不占用设备。

- 用 `--describe` 的 `cases` 和 `acceptance` 核对用例、参数、种子、输出、目标。`protocols` 和 `peaks` 是开发阶段的配置，不可直接当作复测参数。固定实现、输入、分支和版本，记录源码摘要。旧成绩保留供对照，不自动转为新口径。
- [75 项登记](../guides/catalog.md)含 65 项 MBU 和 10 项 MFU。按分类取[目标百分数](mfu_targets.json)，稀疏 CV 为 50，CV 为 80，其余为 90。例如 AddFwdOp 看 MBU 90%，Conv2dFwdOp 看 MFU 80%。清单与本轮确认的分类不符时，提交维护者核对。原文只列了分类示例，不据此改整表。
- 由负责人和组长核对本轮 `MANIFEST.yaml` 的 `op`、`category`、`precision.metric` 和 `precision.threshold`。旧申报、示例阈值或开发 Verify 容差不能自动沿用。阈值未定就标待确认。
- 先完成准备与编译。只用授权的健康、空闲独占卡，核对 950PR/9579（28 Cube、56 Vector）及映射。实测前后记录 `npu-smi info`、卡时钟、占用与软件版本。遇占用或告警立即停测。记录实际测量环境与峰值依据，不使用 950DT 分母。

## 2. 按顺序取得证据

| 检查 | 必须满足 | 留档 |
|---|---|---|
| 正确性 | 本版 pytest 全部通过，无跳过。按官方 case_id 与同输入、同 dtype 的 GPU 参考逐例核对全部输出 | 测试源码、pytest XML、correctness.json、输入与 GPU 参考版本 |
| 精度 | 固定同一输入做三次。每次先汇总所有输出，相对误差 `rel_err` 取最大值且 ≤ 阈值，余弦相似度 `cos_sim` 取最小值且 ≥ 阈值。三次再取最差 | 比对脚本与逐例三次结果。正确性和精度均不可豁免 |
| 性能 | 预热后每例至少三次独立计时，排除编译、预热、主机与 CPU 参考计算。取全部有效设备净耗时的中位数 | 全部原始值、最小与最大值、逐例双指标、环境和曲线 |
| 汇总 | 同一实现和路线，按官方 case_id 等权计算主指标均值。每个用例只计一次，按未舍入值比较 | 平均、最好与最差用例、距目标百分点。漏测或失败不能宣称全量通过 |

**逐例复算**　用秒作单位，MFU = 100 × FLOPs ÷ 中位耗时 ÷ 站点峰值 FLOP/s，MBU = 100 × 读写总字节 ÷ 中位耗时 ÷ 站点峰值 B/s。MFU 峰值按 28 × 频率 Hz × 每核每拍 MAC 数 × 2 核对。记录带宽规格来源，不能把片上容量当 HBM 带宽。读写字节优先使用 msprof 的 DDR/HBM 记录，没有实测时按输入和输出字节分别乘实际访问次数再求和，标明估算依据。同轮不能为提高成绩更换字节算法。

**交付与开发分别留档**　[分阶段提交](../guides/stages.md)仍按开发协议审核 S1–S4，开发的 `results.jsonl` 保存原始采样和算术平均耗时。相同条件的完整原始记录可以按本页另行复算。只有开发均值、单次 Verify 或旧报告时不能反推三次原始值。S4 和自动合并不授予 S5。

## 3. 复核一个算子

先检查测试源码确实运行了当前版本。以下在已有授权和设备条件满足时执行，测试目录按算子说明替换。GPU 对照和 NPU 测量使用该算子的实际入口。仓库的历史 `run.py` 不能代替这些证据。

```bash
python -B -m pytest operators/AddFwdOp/tests -q --junitxml=pytest.xml
# 完成本轮 GPU 对照、精度与性能取证，填写 evidence.json 和本轮 MANIFEST.yaml 后执行
python -B scripts/validation/acceptance.py AddFwdOp --manifest MANIFEST.yaml --evidence evidence.json --output review.json
```

离线复核需要 Python 3.10+ 和 PyYAML。表中每个字段都对应本轮数据。

- `source_revision`、`gpu_reference`、`input_evidence`、`precision_evidence` 分别记录本版来源、GPU 参考及其硬件软件、同输入证明和三次对照原始记录位置。`pytest_xml` 相对于复测表。仅在已核对分类、精度标准后填 `confirmed_manifest=true`。
- `exclusive` 填独占事实，`warmup` 填预热次数，`clock`、`npu_smi`、`cann`、`torch_npu`、`tilelang` 填实际快照或版本。`peak_flops_s` 和 `peak_bytes_s` 填每秒峰值，`peak_source` 写明计算依据。
- `cases` 以官方用例为键。`gpu_passed_outputs` 只填实际对照通过的输出名，`precision_values` 保留三次值，`samples_ms` 填预热后的逐次净耗时，单位毫秒。`read_write_bytes` 配套 `bytes_source`（`msprof` 或 `estimated`）和 `bytes_evidence`。冻结算量为零时用 `flops_evidence` 说明是否确属纯搬运。缺失算量须先核定。
- 例如某例计时为 `[0.012, 0.040, 0.014]` ms，使用 0.014 ms。相对误差若为 `[0.001, 0.012, 0.002]`，按 0.012 对照本例阈值。仅示意取值方法。

脚本核对结构、pytest XML 和逐例数值，输出性能位置及分差。退出码 0 仅表示复算完成。维护者仍须检查实际硬件、取证真实性、同源性和报告。审核通过前不标正式验收。未测全可保存部分记录并标缺项，不补零。原文表格写 `>`，路径 A 写 `≥`，恰好压线时单列待确认，保留原始数值。

## 4. 未过线与留档

未达标先写[评估分析报告](../../templates/operator/验收报告.md)，用同 shape、dtype、输入、种子对比 TileOPs 库中同源的 GPU 调优参考。双方预热后三次取中位数，记录双方软硬件。以 GPU 耗时 ÷ NPU 耗时 ≥ 1 为持平依据。报告和持平证据都具备，才能交维护者评估豁免。不得自行放宽容差、用 MBU 高解释为自动豁免或跳过精度。

原文 `03-算子交付/<算子>/` 对应 `operators/<算子>/`，`05-结果留痕/<日期>/<算子>/` 对应 `reports/runs/<日期>/<算子>/`。复测先存 `reports/local/` 下独立目录或获准的内部证据库，保留原版。按原文补齐 `tests/`、`precision/`、`perf/`、`MANIFEST.yaml` 和 `correctness.json`。算子 PR 仍只改本算子的 `submission/`，在正文给出脱敏证据索引及缺口。正式归档由维护者单独处理，不向公开仓上传私有实现、凭据或原始机器信息。
