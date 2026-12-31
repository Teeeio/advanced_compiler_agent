# GQADenseWithLSEFwdOp 候选复现说明（AscendNPU-IR 路线，S3 优化进度）

## 实现与文件

- `gqa_lse.py`：算子入口 `gqa_dense_with_lse_fwd(q, k, v, is_causal=True, window_size_left=-1, window_size_right=-1, sm_scale=None, softcap=None)`，输出 `(o, lse)`；对对齐因果方形 D=128 形状走自研 TileLang 混合内核，其余参数组合走回退路径。
- `gqa_lse_flash_kernel.py`：自研 D=128 因果 FlashAttention-2 + LSE 持久化 TileLang 混合内核（`build_fwd` / `run_fast`）。28 核持久化 LPT 任务表、因果块跳过、单遍无 running-max softmax、fp32 L0C 跨 KV 累加、S/P/O 双目标（dual-destination）拷贝、Q/K/V L2 提示与输出 `WBH_RED` 写回。
- `gqa_lse_fwd.py`：回退路径；对齐因果形状用 torch_npu 推理注意力算子，其他形状（非因果、window、softcap、自定义 scale、非对齐 S、D!=128、非方形）用纯 PyTorch 实现。

## 依赖与加载

- 设备与环境：Ascend950PR_9579，CANN / RUNTIME / COMPILER / TOOLKIT / OPP 9.2.0，DRIVER 25.7.rc1.10，Python 3.12.9，torch 2.13.0+cpu，torch_npu 2.13.0.rc1，TileLang 0.1.15。
- 编译目标：TileLang Ascend（`target="ascend"`，`TL_ENABLE_FAST_MATH=True`）。
- 将 `candidate/` 目录加入 `PYTHONPATH`（或置于工作目录）后导入：
  `from gqa_lse import gqa_dense_with_lse_fwd`，按官方参数调用并比较 `(o, lse)`。

## 用例、输入与计时口径

- 官方 6 例：`llama-8b-short-float16`、`llama-8b-short-bfloat16`、`llama-8b-long-float16`、`llama-8b-long-bfloat16`、`llama-70b-long-bfloat16`、`llama-8b-long-mha-bfloat16`，全部因果、D=128、Sq=Skv（512 或 2048）、fp16/bf16。
- 输入种子按算子名与 case_id 的 sha256 前 4 字节生成，与官方用例定义一致；每例输出 `o`（输入 dtype）与 `lse`（fp32，`[B,H,Sq]`），6/6 通过官方输出比较（O 最大绝对误差 fp16 0.001953 / bf16 0.015625，LSE 最大误差 ≤1.669e-6）。
- 性能口径：1 GiB int32 刷洗、预热 3 次、采样 15 次、FFTS device-busy 并集均值，协议 `development-only-unlocked`，未锁频；MFU 峰值 378.4704 TFLOPS，MBU 峰值 1.6 TB/s，6 例等权平均。
- 本候选 6 例等权平均 **MFU 78.18%、MBU 41.73%**，平均耗时 152.92 微秒；逐例：short-float16 38.02 µs（60.45%）、short-bfloat16 38.64 µs（59.49%）、long-float16 209.29 µs（87.67%）、long-bfloat16 209.77 µs（87.47%）、long-70b-bfloat16 209.77 µs（87.47%）、long-mha-bfloat16 212.05 µs（86.53%）。目标 MFU 80% 尚未达到。

## 已知限制

- 快路径仅覆盖 `is_causal=True`、`D=128`、`Sq=Skv` 为 128 的倍数且 `S ≤ 2048`、`B ≤ 7`、`H ≤ 127`、fp16/bf16；其他形状走回退路径，回退路径未做性能优化。
- 短例 MFU 约 59%–60%，是平均 MFU 距离 80% 的主要缺口；长例约 86%–88%。
- 输出使用 `WBH_RED` L2 写策略而非 `NORMAL_RED`，为同环境 A/B 实测更快选择；对 L2 行为的依赖尚未在其它负载上确认。
- 本轮基于第三轮单头内核；2 头共享 KV 与手动 Q/K 预取原型均正确但实测更慢，未纳入候选（见 `experience.md`）。
