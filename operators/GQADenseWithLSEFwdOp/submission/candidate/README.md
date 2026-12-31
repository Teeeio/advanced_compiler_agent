# GQADenseWithLSEFwdOp 候选复现说明（OpenTileIR 路线进度）

路线：OpenTileIR 路线；官方 6 例（因果、D=128、Sq=Skv≤2048、fp16/bf16）调用公开推理注意力算子 `torch_npu.npu_fused_infer_attention_score`，设 `softmax_lse_flag=True` 直接取自然对数 LSE 输出，使用 `sparse_mode=2` 加共享 2048×2048 上三角掩码；其余参数组合走纯 PyTorch 回退（`gqa_lse_fwd.py` 的 `_fallback`）。

## 依赖与加载

- Ascend950PR_9579；CANN 9.2.0；Python 3.12.9、torch 2.13.0+cpu、torch_npu 2.13.0rc1、TileLang 0.1.15。本候选官方形状路径不依赖自研 Triton 内核，无需额外编译器补丁。
- 将 `candidate/` 加入 `PYTHONPATH`；`opentile_runner.py` 的 `factory(op_name, case)` 读取参数 `is_causal/window_size_left/window_size_right/sm_scale/softcap` 并返回 `opentile` 实现。

## 用例、输入与计时口径

官方 6 例全部验证通过（最大绝对误差 fp16 约 0.00195、bf16 约 0.0156，LSE 误差约 1e-6）。官方输入为 `q,k,v`；输出 `o`（输入 dtype）和 `lse`（fp32，形状 `[B,H,S_q]`）。计时口径：1 GiB 刷洗、预热 3 次、采样 15 次、设备忙碌区间并集均值，未锁频，协议 `development-only-unlocked`。6 例等权平均 MFU 66.29%、MBU 34.55%，平均耗时 178.0 微秒；短例 47.7/48.5 微秒（MFU 48.2%/47.4%），长例 242.0～244.9 微秒（MFU 74.9%～75.8%）。目标 MFU 80% 尚未达到。

## 已知限制

- 短序列用例只有约 48 微秒，MFU 约 48%，是平均 MFU 的主要缺口；长序列约 75%～76%，距 80% 仍需优化。
- 回退路径仅用于官方形状之外的参数组合，尚未做性能优化；本次仅验证官方 6 例。
