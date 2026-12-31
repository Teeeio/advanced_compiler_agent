# 从 TileOPs 到一份复测回执

适用协议 `2026-12-30-tileops-v2`。[逐项查来源](tileops-audit.md) · [完整验收步骤](README.md) · [清单模板](../../templates/operator/MANIFEST.yaml) · [报告模板](../../templates/operator/验收报告.md)

## 1. 先做离线准备

在仓库根目录运行。下面以 AddFwdOp 为例。纯查表和生成空表只需 Python 3.10+。同名证据文件不会被覆盖。

```bash
OP=AddFwdOp
python -B scripts/stages/check.py "$OP" --describe
python -B scripts/validation/acceptance.py "$OP" --template --output evidence.json
```

按表中的 `rule.source` 选择**一套**已审阅的源码。主来源是 [yyttt6/TileOPs 的 ascend950](https://github.com/yyttt6/TileOPs/tree/2362d1e9d7f48407867bd2463b0bbfee3ab2c023)。以下准备一次即可。已有该提交的本地副本可直接设 `UP`。另外四项将 `UP` 改为本仓对应的 `TileOPs-ascend950` 或 `TileOPs`。切换来源必须换 Python 进程。

```bash
UP="$PWD/../tileops-2362d1e"
git clone --branch ascend950 https://github.com/yyttt6/TileOPs.git "$UP"
git -C "$UP" switch --detach 2362d1e9d7f48407867bd2463b0bbfee3ab2c023
export PYTHONPATH="$PWD/scripts/validation:$UP:$UP/src"
python -B scripts/validation/acceptance.py "$OP" --audit
```

`--audit` 在独立进程中核对团队当前用例在原生入口中的 ID、参数、输出、方法和源文件摘要。若原生入口缺用例或输出覆盖，须补齐并验证适配后才能正式验收。使用该来源的完整 benchmark 环境，主来源要求 torch 2.13 系列、TileLang 0.1.15 和对应依赖。测量使用单独进程。核对通过只表示用例与来源匹配。

在独立目录填本轮 `MANIFEST.yaml`，例如 AddFwdOp 用 `op: AddFwdOp`、`category: other`、`precision: {metric: tileops, evidence: precision/}`。按算子确认分类与比较器后再设 `evidence.json` 的 `confirmed_manifest=true`。清单的 `perf.unit: ratio` 用 0.9 表示 90%，复测 JSON 和报告用百分数。历史申报及四份原文保留原样。

## 2. 让复测程序写入三轮精度回执

先跑本版全量 pytest 并保存 JUnit XML。用获准的 GPU 参考环境执行当前清单对应的测试，保留原生负对照结果（如有）、参考提交和硬件软件记录。按同一用例冻结实际输入及 GPU 全输出，保存成一个数据包。随机输入即使同种子也可能因硬件不同而不同，须复用真实张量。没有 GPU 时可使用经核实的同输入留档。

下面的 Python 示例用于原生入口已通过 `--audit` 的算子。调用方提供已核验的本地数据包读取器和算子适配器。

```python
import hashlib
from tileops_precision import compare_three, formal_cases

def collect_precision(op, evidence, package_for, load_batch, adapter_for):
    for case in formal_cases(op):
        path = package_for(case.id)          # pathlib.Path，每例一份可信的留档
        digest = hashlib.sha256()
        with path.open("rb") as src:
            for block in iter(lambda: src.read(1024 * 1024), b""):
                digest.update(block)
        payload = load_batch(path)
        row = evidence["cases"][case.id]
        row["precision_runs"] = compare_three(
            op, case, payload, adapter_for(case), gpu_sha256=digest.hexdigest()
        )
```

- `op` 是仓库算子名。`formal_cases(op)` 按团队当前用例顺序解析原生入口及适配器。`payload` 包含 `operator`、`case_id`、`case_set`、`seed`、`inputs` 和 `outputs`。`case_set` 取自本轮验收模板，随每轮回执保存。逐项核对输入值、shape、dtype、标量和顺序。`inputs` 是调用参数元组。`outputs` 按模板顺序存放，单输出保持原 API 结构，缺省槽保留 `None`。
- RoPE Round 11 的输入顺序为 `positions`、`query`、`key`、`cos`、`sin`。Phi 单 Q 用例的 `key` 填 `None`，输出只有 Q。GPU 参考须来自同一批输入，按登记的原生 `Exact` 规则核对全部输出。
- `adapter_for(case)` 返回 `run(*inputs)`，用当前 NPU 实现执行并返回所有结果，含写回值。比较时输入、实际输出和参考输出放在比较器支持的同一设备上。必要时由适配器把数据移到 NPU 并将输出带回比较端。采样算子的适配器还必须支持原生探针的输入规格。拷贝、精度、分布检查都排除在性能计时之外。
- [比较工具](../../scripts/validation/tileops_precision.py)每轮从原输入克隆，调用 `case.workload.verification(*inputs)` 与 `workloads.numerics.compare_outputs`。分布探针随轮执行。禁止 `python -O`、修改容差、降级到通用 allclose 或手填通过记录。`max_abs_err` 是诊断值。原生负对照在 GPU 参考流程执行，离线复核不会重跑。
- 任一轮异常即保留原始日志并标明例号、原因，禁止挑三次成功记录。`partial` 例只保留已有的局部对照作为开发证据，列出缺失输出，不跑正式全量判定。

## 3. 复算与人工核验

逐例保存三轮回执、原始对照日志和预热后至少三次的设备净耗时。补齐[设备、算量、字节和证据字段](README.md)，用 PyYAML 读取本轮清单。

```bash
python -B scripts/validation/acceptance.py "$OP" --manifest MANIFEST.yaml --evidence evidence.json --output review.json
```

复核脚本检查用例版本、回执、三轮覆盖、摘要一致性与性能统计。维护者仍须核对设备独占和原始材料。缺少正式精度适配时按实际证据提交开发进度，待补齐后申请 S5。正式验收成绩来自 950PR 实测。
