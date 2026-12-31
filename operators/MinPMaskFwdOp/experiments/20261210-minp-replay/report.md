# MinPMaskFwdOp · 20261210-minp-replay

**历史数据复算，未重新上卡**　liqianrui（原始交付） / Teeeio（复算整理） · 经验待复验 · 未作正式验收

复算 2026-12-10 归档的两阶段基线与已有分块实现。候选按 batch 和词表大小分派计算，复用 UB 中的输入。此次只整理证据，未修改内核。

## 性能对比

8 例中 8 例可比，共 240 个可比样本。8 例加速，0 例回退，0 例持平。

| 指标 | 基线 | 候选 |
|---|---:|---:|
| 各例中位耗时之和 | 620.141 µs | 169.669 µs |
| MFU | 1.349% | 4.932% |
| MBU | 39.953% | 146.029% |

**整体加速比 3.655×**。基线总耗时除以候选总耗时。两项利用率按总操作量和总字节数除以对应峰值与总耗时的乘积计算。

950PR 分类线为 **MFU > 90%**。候选汇总值与线相差 **-85.068 个百分点**，逐例超过该线的有 **0/8** 例。

| 用例 | 形状与类型 | 基线 µs | 候选 µs | 加速比 | 候选 MFU | 差值（百分点） | 候选 MBU |
|---|---|---:|---:|---:|---:|---:|---:|
| `llama-8b-b1-bfloat16` | [1, 128256] · bfloat16 | 10.799 | 2.991 | 3.610× | 0.363% | -89.637 | 10.720% |
| `llama-8b-b1-float32` | [1, 128256] · float32 | 10.810 | 3.675 | 2.941× | 0.295% | -89.705 | 17.450% |
| `llama-8b-b64-bfloat16` | [64, 128256] · bfloat16 | 50.843 | 19.210 | 2.647× | 3.613% | -86.387 | 106.825% |
| `llama-8b-b256-float16` | [256, 128256] · float16 | 192.614 | 50.097 | 3.845× | 5.542% | -84.458 | 163.851% |
| `llama-8b-b256-bfloat16` | [256, 128256] · bfloat16 | 192.646 | 49.261 | 3.911× | 5.636% | -84.364 | 166.632% |
| `qwen3-235b-b128-bfloat16` | [128, 151936] · bfloat16 | 117.128 | 32.072 | 3.652× | 5.127% | -84.873 | 151.596% |
| `deepseek-v3-b17-bfloat16` | [17, 129280] · bfloat16 | 20.372 | 6.095 | 3.342× | 3.049% | -86.951 | 90.147% |
| `llama2-7b-b100-float16` | [100, 32000] · float16 | 24.929 | 6.268 | 3.977× | 4.317% | -85.683 | 127.636% |

## 验证与限制

- 正确性　归档的同设备 PyTorch 参考测试 29/29 通过，8 个计时用例的两版输出均通过核对。
- 精度　GPU–NPU 独立精度未测。原报告的 H200 公开性能数据只用于速度对照。
- 限制　原测试允许共享，未锁频。MFU 未过线，原报告 7 项 H200 可比记录仅 3 项不慢于 GPU，未满足整体豁免。MBU 可因缓存复用超过 100%，不能据此推断实际 HBM 利用率。

## 测量条件

- Ascend950PR_9579 · CANN 9.2.0 · Driver 26.2.rc1 · TileLang 0.1.15 · torch 2.13.0+cpu · torch-npu 2.13.0rc1
- `minp-site-paired-ffts-platform-clock-v1` · 未证实锁频 · 未证实独占。物理卡 3，同进程同输入，三轮顺序为基线先、候选先、基线先。每轮每版预热 3 次、采样 5 次，每次调用前驱逐 1 GiB 缓存。取 FFTS 设备执行区间并集，排除编译、预热、驱逐和主机间隙。每例每版取 15 次中位数。平台默认时钟，允许共享。
- MFU　2×B×V + 2×B，按最大值归约和比较计等价操作，使用 FP32 Vector 参考峰值。（23,654,400,000,000 ops/s）
- MBU　2×B×V×元素字节数 + 4×B，按逻辑接口流量估算，未实测 HBM 流量。（1,600,000,000,000 B/s）

## 候选经验

- **假设**　两阶段实现重复读取 logits。若在统一缓冲区（UB）保留行片段，可能减少计算最大值后再次过滤时的读流量。
- **操作**　沿用旧分支优化内核。小 batch 用多个向量核（AIV）协作处理一行，中等 batch 每对 AIV 各保留半行，大 batch 重叠预取和归约。短词表采用整行驻留。
- **适用范围**　Ascend950PR_9579 的 MinP 掩码前向。仅覆盖记录中的 8 个形状和类型组合，batch 为 1 至 256，词表长度为 32000 至 151936。
- **观察**　两版同卡交替计时，8 例均加速。最低收益出现在 B64、V128256、bfloat16，最高收益出现在 B100、V32000、float16。
- **风险**　同时改变任务划分、输入驻留和流水调度，无法单独归因于 UB 复用。共享设备和时钟可能影响结果。三轮为重复测量，未记录三轮独立优化。
- **下一次复验**　在可独占并核对频率的 950PR 上固定输入，先复测最低收益用例，再仅切换 UB 驻留策略，核对输出、设备耗时和实测读流量。补齐 GPU 精度对照并复跑全部用例后再评审。

## 源码与证据

- [基线源码](../../../../operators/MinPMaskFwdOp/kernel/baseline.py) · `7431a58ecb83f3101344b8627e7d99bb70cca160`
- [候选源码](../../../../operators/MinPMaskFwdOp/kernel/min_p.py) · `b502eca2fce6b63ddfe3a21d894c08ffc003c1d1`
- [operators/MinPMaskFwdOp/kernel/SOURCE.md](../../../../operators/MinPMaskFwdOp/kernel/SOURCE.md)
- [operators/MinPMaskFwdOp/perf/samples.jsonl](../../../../operators/MinPMaskFwdOp/perf/samples.jsonl)
- [operators/MinPMaskFwdOp/perf/result.json](../../../../operators/MinPMaskFwdOp/perf/result.json)
- [operators/MinPMaskFwdOp/perf/environment.json](../../../../operators/MinPMaskFwdOp/perf/environment.json)
- [operators/MinPMaskFwdOp/evidence/correctness.json](../../../../operators/MinPMaskFwdOp/evidence/correctness.json)
- [operators/MinPMaskFwdOp/evidence/post_measurement_annotation.json](../../../../operators/MinPMaskFwdOp/evidence/post_measurement_annotation.json)
- [operators/MinPMaskFwdOp/perf_opt/opt_log.md](../../../../operators/MinPMaskFwdOp/perf_opt/opt_log.md)
- [operators/MinPMaskFwdOp/验收报告.md](../../../../operators/MinPMaskFwdOp/验收报告.md)

[实验定义](experiment.yaml) · [记录](results.jsonl) · [环境](environment.json) · [经验](experience.yaml) · [提交规范](../../../../CONTRIBUTING.md)
