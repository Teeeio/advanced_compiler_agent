# AmaxFwdOp 的 950PR 开发复测

**第二轮平均 MBU 为 70.3757%，距 90% 还差 19.6243 个百分点。** 任务集五例通过项目正确性检查。云端没有站点锁频配置，宿主独占未核实，Python 3.12.9 为 Clang 构建。此处只记录开发结果，经验等待复验。

| 测试 | 生成器提交 | 原版 → 组合版 MBU | 算子均值变化 | 计时窗口 | 设备上脚本耗时 |
|---|---|---|---:|---:|---:|
| [R41](../../../operators/AmaxFwdOp/experiments/amax-950pr-r41/report.md) | `199c37d1` | 67.0311% → 69.2913% | +2.2602 点 | 198 | 225 秒 |
| [R42](../../../operators/AmaxFwdOp/experiments/amax-950pr-r42/report.md) | `23519c09` | 66.1540% → 70.3757% | +4.2217 点 | 195 | 229 秒 |

每轮独立复测相同的原版。比较同一行内的差值。两次原版成绩相差 0.88 点，未做两版候选交错对照。每例使用 15 次设备耗时的算术平均计算 MBU，带宽峰值 1.6 TB/s，五例等权。R42 五例平均耗时下降 2.99%。FP32 沿用原路径，耗时上升 0.41%，未触发 5% 的单例回退门限。

## 从候选到结果

1. 固定输入清单、种子、字节数、基线和候选范围。现有 Optimizer 的 `operator_trial.prepare` 冻结计划、排序并检查路由。本次给足预算，跑完全部预设候选。优化方案由开发者提供，单次测量无法分离 Agent、排序策略或测试漏斗的贡献。
2. 初筛与全量共用 `bench.py`。调用原项目的 `benchmark_case` 核对输出与输入完整性，预热时记录真实路径。每个设备窗口只包含一次调用，缓存清洗 1 GiB 和同步放在窗口外，FFTS 按设备忙碌区间并集计时。新路径另测全负、NaN、无穷和极值。
3. 初筛只测受影响的用例，每例 3 个窗口。回测原版，若两次参考耗时相差超过 5%，保留原路径。初筛均值和中位数均须比两次参考中较快的一次再快 2% 以上。R42 的 5 种调度共测 11 个组合，花费 33 个候选窗口、12 个原版回测窗口。最后对同一份 [候选源码](../../../operators/AmaxFwdOp/experiments/amax-950pr-r42/candidate.py) 做 75 个窗口的全量复测。
4. `operator_trial.review` 检查计划与实际加载文件的摘要、路由、用例身份、整体和单例回退。开发版提升、目标达成、正式验收分开记录。[短测](../../../operators/AmaxFwdOp/experiments/amax-950pr-r42/screen.json) 和 [完整对照](../../../operators/AmaxFwdOp/experiments/amax-950pr-r42/results.jsonl) 均保留。

## 为什么仍有差距

三维输入沿首尾两个轴归约，按原布局分面读入，保留向量部分结果后合并。两轮耗时均约 5.18 µs。长行和两种隐藏层输入用 16 位有符号极值和无符号最大值处理负数与 NaN，最后只做一次水平归约。

另外三例固定时，两项约 4 MiB 的输入须平均达到 92.82% MBU。若两例同分，对应耗时约 2.82 µs，目前实测为 7.11 和 5.18 µs。下一步应先用同计时后端测相同读入和写出规模的搬运开销，再决定是否值得继续改归约。纯搬运探针只能做诊断，不能进入成绩。

## 复现

从仓库根目录离线重放两次选路、平均值和当前版本候选文件，需 Python 3.11+ 和 PyYAML。

```bash
python -B scripts/verification/amax950/test_funnel.py
python -B scripts/check_submission.py operators/AmaxFwdOp/experiments/amax-950pr-r42
```

在已分配的空闲单卡 950PR 上，先核对设备无告警且与 [开发环境](../../../operators/AmaxFwdOp/experiments/amax-950pr-r42/environment.json) 一致。激活对应 Python 和 CANN 环境后，在仓库根目录执行下列命令。新目录保留脚本、执行源码、原始窗口和结果。R41 使用对应的生成器提交。

```bash
root="$PWD"
out=$(mktemp -d)
cp scripts/verification/amax950/{bench,funnel,small,staged}.py "$out/"
if test -f scripts/verification/amax950/stream.py; then cp scripts/verification/amax950/stream.py "$out/"; fi
cp tilelang-mlir-ascend-950/.agents/tools/{operator_trial,operator_plan,optimizer_feedback}.py "$out/"
cd "$out"
export PYTHONDONTWRITEBYTECODE=1 TILELANG_CACHE_DIR="$out/cache" OMP_NUM_THREADS=4
python -u funnel.py "$root/TileOPs-ascend950"
```

验收基线的 Amax 文件 SHA-256 为 `e47c4db9b0ef695c99f95e4c7d56b03c0ea490433437debb86538b96de903bff`。实测源树来自上游 `479b66f5396335d074ea5dbf6fc25aab64c862ca` 的 TileOPs-ascend950。复现时应核对完整源树指纹，若有差异请使用该上游快照。
