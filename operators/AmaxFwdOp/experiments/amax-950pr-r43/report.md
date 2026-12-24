# AmaxFwdOp · amax-950pr-r43

**本次测量**　Teeeio · 经验待复验 · 未作正式验收

**R43 开发实测**　基线是上一版 R42。每种调度与基线交错运行 5 组，每组 3 次。诊断数据单列。用相同的参考答案和设备计时后端复测所有输入。详见 [逐例决策](decision.json)。

## 性能对比

5 例中 5 例可比，共 150 个可比样本。3 例加速，2 例回退，0 例持平。

**等权平均 MBU　70.2716% → 70.4064%**，变化 +0.1349 个百分点。开发目标为 90%，候选减目标为 -19.5936 个百分点。

每例先取设备耗时的算术平均值，再计算利用率。完整清单内各例权重相同。

| 用例 | 形状与类型 | 基线 µs | 候选 µs | 加速比 | 基线 MBU | 候选 MBU | 变化（百分点） |
|---|---|---:|---:|---:|---:|---:|---:|
| `long-seq-bfloat16` | [64, 32768] · bfloat16 | 7.165 | 6.873 | 1.043× | 36.585% | 38.141% | +1.556 |
| `3d-multidim-float16` | [4, 128, 4096] · float16 | 5.170 | 5.198 | 0.995× | 50.710% | 50.438% | -0.272 |
| `hidden-state-float16` | [2048, 4096] · float16 | 12.520 | 12.452 | 1.006× | 83.772% | 84.233% | +0.462 |
| `hidden-state-bfloat16` | [2048, 4096] · bfloat16 | 12.474 | 12.707 | 0.982× | 84.081% | 82.538% | -1.543 |
| `mlp-intermediate-float32` | [2048, 11008] · float32 | 58.587 | 58.301 | 1.005× | 96.209% | 96.682% | +0.472 |

## 验证与限制

- 正确性　两版各 5/5 例通过任务集输出检查。各例校验输出数量与最大绝对误差见 results.jsonl。
- 精度　本轮未做独立 GPU 对照，保留开发环境原始输出校验结果。
- 限制　未锁频，未证明宿主机独占。基线全测、候选筛选和最终全测按顺序进行。候选提交号指向生成器版本，以该版本 funnel.render、上游原始源码及 routes 合成的实际候选见 candidate.py。未作正式验收。

## 测量条件

- Ascend950PR_9579 · CANN 9.2.0 · Driver 25.7.rc1.10 · TileLang 0.1.15 · torch 2.13.0+cpu · torch-npu 2.13.0.rc1
- `development-only-unlocked` · 未证实锁频 · 未证实独占。每次先清洗 1 GiB 缓存，每例预热 3 次、采样 15 次。FFTS 设备忙碌区间并集，排除清洗核。仅计入两次完整清单。
- MFU　原算子 eval_roofline 的声明操作量（378,470,400,000,000 ops/s）
- MBU　原算子声明的输入和输出字节数（1,600,000,000,000 B/s）

## 候选经验

- **假设**　两个短输入的耗时主要受数据搬运方式影响。分段读入可与前段归约重叠。
- **操作**　冻结候选与基线，先筛选再组合路径，最终五例统一复测。入选路径为 long-seq-bfloat16 → overlap、3d-multidim-float16 → stream、hidden-state-float16 → compact、hidden-state-bfloat16 → compact
- **适用范围**　Ascend950PR_9579，TileLang 0.1.15，仅覆盖本轮 5 种形状和数据类型组合。
- **观察**　按均值计，long-seq-bfloat16 贡献 +0.3111 个百分点。平均耗时增加的用例为 3d-multidim-float16 +0.539%、hidden-state-bfloat16 +1.870%。
- **风险**　短用例对时钟和执行顺序敏感。小幅差异可能来自噪声，候选筛选结果不能证明通用优化收益。
- **下一次复验**　同卡交错复测，核对实际执行路径和精度。按完整五例等权 MBU 检查 90% 目标，并复核单例回退。

## 源码与证据

- [基线源码](../../../../operators/AmaxFwdOp/experiments/amax-950pr-r42/candidate.py) · `e160a1fa4fe345feb7fa96dd6fc30c35fafe2372`
- [候选源码](../../../../operators/AmaxFwdOp/experiments/amax-950pr-r43/candidate.py) · `e3c3ba682c6148aee3740d7886754e29181edad8`
- [operators/AmaxFwdOp/experiments/amax-950pr-r43/decision.json](../../../../operators/AmaxFwdOp/experiments/amax-950pr-r43/decision.json)
- [operators/AmaxFwdOp/experiments/amax-950pr-r43/diagnostic.json](../../../../operators/AmaxFwdOp/experiments/amax-950pr-r43/diagnostic.json)
- [operators/AmaxFwdOp/experiments/amax-950pr-r43/results.jsonl](../../../../operators/AmaxFwdOp/experiments/amax-950pr-r43/results.jsonl)
- [operators/AmaxFwdOp/experiments/amax-950pr-r43/screen.json](../../../../operators/AmaxFwdOp/experiments/amax-950pr-r43/screen.json)

[实验定义](experiment.yaml) · [记录](results.jsonl) · [环境](environment.json) · [经验](experience.yaml) · [提交规范](../../../../CONTRIBUTING.md)
