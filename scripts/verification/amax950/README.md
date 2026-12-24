# AmaxFwdOp 的 950PR 开发复测

**保留 R43 实现。五例平均 MBU 最新复测 70.1949%，距 90% 差 19.8051 个百分点。** 五例均通过项目正确性检查。云端缺少站点锁频配置，宿主独占未核实，Python 3.12.9 为 Clang 构建。结果仅用于开发，经验等待复验。

| 测试 | 生成器提交 | 当轮基线 → 组合版 MBU | 算子均值变化 | 计时窗口 | 设备上脚本耗时 |
|---|---|---|---:|---:|---:|
| [R41](../../../operators/AmaxFwdOp/experiments/amax-950pr-r41/report.md) | `199c37d1` | 67.0311% → 69.2913% | +2.2602 点 | 198 | 225 秒 |
| [R42](../../../operators/AmaxFwdOp/experiments/amax-950pr-r42/report.md) | `23519c09` | 66.1540% → 70.3757% | +4.2217 点 | 195 | 229 秒 |
| [R43](../../../operators/AmaxFwdOp/experiments/amax-950pr-r43/report.md) | `e3c3ba68` | R42 70.2716% → 70.4064% | +0.1349 点 | 285 | 211 秒 |
| [R44](placement_screen.json) | `d78f0b6f` | R43 70.2499%，初筛后停止 | 无新组合版 | 180 | 140 秒 |
| [R45](cache_screen.json) | `405de1ce` | R43 70.1949%，初筛后停止 | 无新组合版 | 285 | 203 秒 |

每例取 15 次设备耗时的算术平均计算 MBU，带宽峰值 1.6 TB/s，五例等权。只在同一行内计算增益。R41 和 R42 分别与原版比较。R43 使用 R42 作基线。R44 和 R45 都与同一份 R43 源码比较。R43 三次实测极差 0.2115 点，超过 R43 当轮整体增益，尚无稳定提升的证据。

## 影响最大的两个用例

R43 固定其余三例的成绩时，长序列和三维归约这两项 4 MiB 输入需要平均达到 93.27% MBU 才能使算子达标。若两者同分，各自需约 2.81 µs。R43 全测分别为 6.873 和 5.198 µs。

下表为 [R43 交错诊断](../../../operators/AmaxFwdOp/experiments/amax-950pr-r43/diagnostic.json)，单位为 µs。保留输入输出规模，用 `traffic` 读入全部数据，只对片上首尾向量做校验。用 `scan` 扫描全部片上向量。两种校验均和 CPU 逐位对照，均不参与 Amax 成绩和选型。

| 用例 | R42 | 首尾校验 | 全部扫描 | 合并写回 | 双缓冲读入 |
|---|---:|---:|---:|---:|---:|
| 长序列 BF16 | 7.198 | 6.821 | 6.874 | 7.220 | 7.018 |
| 三维 FP16 | 5.206 | 5.011 | 5.056 | 5.156 | 未测 |

首尾校验仍耗费原路径约 95% 和 96% 的时间，说明沿用当前读写布局、只减少归约指令，预计收益有限。校验也有调度、运算和写回开销，不能据此推算纯搬运耗时或硬件极限。

长序列把每个计算块一次读入 128 KiB 改成双缓冲分两次各读 64 KiB，初筛五组全胜。最终全测从 7.165 降到 6.873 µs，耗时减少 4.08%。另两例沿用原路径，三维 FP16 和隐藏层 BF16 耗时分别上升 0.54% 和 1.87%，未超过 5% 的单例回退门限。

R44 以 R43 为对照。长序列反转奇数块的读入顺序只快 0.35%，赢 3/5 组。跨行配对、长序列 56 块、三维 43 块和三维 56 块均为 0/5。没有候选晋级，省去 75 个最终全测窗口。

R45 只改一项 L2 读写提示。四个 16 位用例分别试读入 `NOTALLOC_KEEP` 和 `NORMAL_PREF`，两个慢用例另试写回 `WBH_FV`。十组均通过正确性检查，均未达到晋级条件。三维 FP16 预取在交错初筛中从 5.326 降至 5.276 µs，赢 4/5 组，耗时只降 0.94%。长序列三种策略平均耗时均增加。初筛结果不计入 MBU。

R45 全测中，长序列和三维分别为 7.099 和 5.161 µs。若其余三例不变，两例平均需达到 93.375% MBU，若同分则各需约 2.81 µs。

## R46 · 提前发出读取，等待真机验证

R43 生成的 ASC 在循环内发出一次读取，随后等待对应事件、执行归约。R46 的 [四个候选](ahead.py) 先给每笔读取分配独立的片上缓冲区，发出全部读取并分别设置事件，再逐笔等待和归约。代码顺序已核实，硬件上能否隐藏等待时间尚无实测结论。

| 用例 | `ahead` 每块读入 | `split` 每块读入 |
|---|---|---|
| 长序列 BF16 | 32 块，每块 2 × 64 KiB | 32 块，每块 4 × 32 KiB，每行分两段合并 |
| 三维 FP16 | 32 块，每块 4 × 32 KiB | 64 块，每块 4 × 16 KiB，每块处理两行 |

生成器提交为 `6a0bc77e`。本地同步 CPU 模型重放四份 ASC，36 组输入与 `torch.amax` 对照通过，覆盖分段首尾极值、全负、无穷和正负 NaN。该检查不能验证 NPU 编译、异步竞争和性能。

三次设备预检都在算子执行前停止。首次 `npu-smi info` 返回 `-8010`，再次查询超时。第三次在项目环境加载前取得 950PR 映射，但单卡健康查询超时。共采集 0 个设备计时窗口，继续保留 R43。恢复后按原规则筛选，至少赢 4/5 组且平均耗时降低超过 2% 才进入五例全测。若某一例回退超过 5% 或整体没有改善，保留原版。

## 从候选到结果

1. 固定输入清单、种子、字节数、基线和候选范围。现有 Optimizer 的 `operator_trial.prepare` 冻结计划、排序并检查路由。本次给足预算，跑完全部预设候选。优化方案由开发者提供，单次测量无法分离 Agent、排序策略或测试漏斗的贡献。
2. 初筛与全量共用 `bench.py`。调用原项目的 `benchmark_case` 核对输出与输入完整性，预热时记录真实路径。每个设备窗口只包含一次调用，缓存清洗 1 GiB 和同步放在窗口外，FFTS 按设备忙碌区间并集计时。新路径另测全负、NaN、无穷和极值。
3. R41、R42 初筛只测受影响的用例，每例 3 个窗口。回测原版，若两次参考耗时相差超过 5%，保留原路径。初筛均值和中位数均须比两次参考中较快的一次再快 2% 以上。
4. R43 至 R45 每个方案测五组，每组预热 3 次、测量 3 次，相邻组颠倒顺序。真实候选必须至少赢四组且均值耗时下降超过 2%。初筛直接调用候选，只有对照走算子调度入口。候选身份由构建参数和执行顺序记录，多个候选可能共享设备核名。三轮各有 75 个基线窗口，初筛分别为 135、105 和 210 个窗口，只有 R43 进入 75 个窗口的最终全测。
5. 入选方案合成同一份源码，再走完整算子接口复测五例。全量基线和组合版顺序测量。`operator_trial.review` 核对文件摘要、路径、用例、整体及单例回退。开发版提升、目标达成、正式验收分开记录。见 [R43 初筛](../../../operators/AmaxFwdOp/experiments/amax-950pr-r43/screen.json) 和 [完整对照](../../../operators/AmaxFwdOp/experiments/amax-950pr-r43/results.jsonl)。

## 复现

在仓库根目录离线重放五轮选路、平均值和保留的候选文件，需 Python 3.11+ 和 PyYAML。

```bash
python -B scripts/verification/amax950/test_funnel.py
python -B scripts/check_submission.py operators/AmaxFwdOp/experiments/amax-950pr-r43
# 另在 TileLang 0.1.15 昇腾环境中核对 R45 十种实现生成的 ASC，除函数名外只允许对应 L2 模式变化
ASCEND_NPU_ARCH=dav-3510 python -B scripts/verification/amax950/check_cache_codegen.py
# R46 离线验证读取大小、事件配对、计算与写回顺序
ASCEND_NPU_ARCH=dav-3510 python -B scripts/verification/amax950/check_ahead_codegen.py
```

在已分配的空闲单卡 950PR 上，先核对设备无告警且与 [开发环境](../../../operators/AmaxFwdOp/experiments/amax-950pr-r43/environment.json) 一致。激活对应 Python 和 CANN 环境后，在仓库根目录执行下列命令。每次使用新目录，保留脚本、执行源码、原始窗口和结果。R41 使用对应的生成器提交。

```bash
root="$PWD"
out=$(mktemp -d)
cp scripts/verification/amax950/*.py "$out/"
cp tilelang-mlir-ascend-950/.agents/tools/{operator_trial,operator_plan,optimizer_feedback}.py "$out/"
cd "$out"
export PYTHONDONTWRITEBYTECODE=1 TILELANG_CACHE_DIR="$out/cache" OMP_NUM_THREADS=4
# 每个目录只执行一项。默认复现 R45。新候选使用 R46 命令。
# python -u funnel.py "$root/TileOPs-ascend950"             # R42
# python -u diagnose.py "$root/TileOPs-ascend950"           # R43
# python -u diagnose.py "$root/TileOPs-ascend950" --placement # R44
python -u diagnose.py "$root/TileOPs-ascend950" --cache-policy # R45
# python -u diagnose.py "$root/TileOPs-ascend950" --issue-ahead # R46
```

验收基线的 Amax 文件 SHA-256 为 `e47c4db9b0ef695c99f95e4c7d56b03c0ea490433437debb86538b96de903bff`。实测源树来自上游 `479b66f5396335d074ea5dbf6fc25aab64c862ca` 的 TileOPs-ascend950。复现时应核对完整源树指纹，若有差异请使用该上游快照。
