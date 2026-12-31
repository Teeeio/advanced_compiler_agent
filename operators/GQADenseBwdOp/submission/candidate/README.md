# GQADenseBwdOp 开发复测

入口为 [gqa_dense_bwd.py](gqa_dense_bwd.py) 的 GQADenseBwdOp。环境和单文件源码 SHA-256 见 [environment.json](../environment.json)。仅覆盖团队清单中的因果注意力、D 为 128、序列长度为 128 的整数倍、无局部窗口及 softcap 的输入。分组 BF16 路径使用 FP16 点积输入，极值限制见[经验](../experience.md)。

1. 依照 [OpenTile 环境说明](../../../../docs/guides/opentile.md) 检查 950PR、CANN 9.2.0、Python 3.12.9、Torch 2.13.0+cpu、torch-npu 2.13.0.rc1、Triton 3.6.0 和 TileLang 0.1.15。先确认卡位授权和健康状态，核对当前 Triton 目标为 opentile_ascend、架构为 Ascend950PR_9579。
2. 从仓库根目录运行 `python -B scripts/stages/check.py GQADenseBwdOp --describe` 核对 16 例。参考实测版本 a86cac09 的 TileOPs-ascend950。用 tileops.manifest 的 load_workloads 和 instantiate 构造用例，用 benchmarks.api.Case 绑定 attention.ENTRIES。按 [逐例记录](../results.jsonl) 设置 torch.manual_seed，使用每例 arguments 初始化本目录候选类，不加载默认实现。
3. 用 ENTRIES 中的 binder 绑定候选，调用 benchmarks.ascend.runner.benchmark_case 检查全部三个输出与零梯度对照。按团队 [DevTimer.sample](../../../FP8QuantPerTokenGroupFwdOp/submission/candidate/timer.py) 计时，预热 3 次，正式采样 15 次，每次刷新 1 GiB，收集行归约、dK/dV 和 dQ 三个内核的设备忙碌区间并集。排除编译和主机等待。每例以平均耗时按 378.4704 TFLOP/s 和 1.6 TB/s 换算指标。
4. 离线复核时在仓库根目录运行 `python -B scripts/stages/check.py GQADenseBwdOp`。记录包含三个内核各编译阶段的摘要和逐次耗时。正式验收另需同输入 GPU 对照与三轮原生精度证据。
