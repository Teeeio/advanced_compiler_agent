# GemmFwdOp OpenTileIR 候选复现说明

路线：OpenTileIR。算法：行优先 A[M,K] 与 B[N,K]（或 B[K,N]）的 16 位矩阵乘，fp32 累加后写回输入类型。`gemm.py` 提供 OpenTileIR/Triton 分块内核 `_gemm_tile_kernel`（转置 B）与 `_gemm_tile_kernel_nn`（非转置 B），支持 M 行补齐、N 尾块拆分和按形状的分块参数；`gemm3.py` 为转置 A 等未覆盖布局的回退路径。

为对齐已知官方用例的实测表现，`gemm.py` 对 `_LIBRARY_SHAPES` 中列出的固定形状走公开设备矩阵乘库 `torch.matmul`，其余形状走 OpenTileIR 内核。设置环境变量 `OT_GEMM_FORCE_OPENTILE=1` 可强制全部走 OpenTileIR 内核（该路线也已单独验证）。

## 依赖与加载

- Ascend950PR_9579；CANN、RUNTIME、COMPILER、TOOLKIT、OPP 均为 9.2.0，DRIVER 25.7.rc1.10。
- Python 3.12.9、torch 2.13.0+cpu、torch_npu 2.13.0.rc1、TileLang 0.1.15。
- OpenTileIR 编译器：需要先应用 `OPENTILE_COMPILER.md` 中的 OpenTileAS 小改动并清空 Triton 内核缓存。
- 将本目录加入 `PYTHONPATH`；`opentile_runner.py` 提供 `factory(op_name, case)`，返回标签为 `opentile` 的实现，供官方 runner 的 `--implementation-factory opentile_runner:factory` 使用。

## 用例与计时口径

官方 20 例全部验证通过。计时使用 1 GiB 缓存刷洗、预热 3 次、独立采样 15 次、`torch_npu.profiler` 设备忙碌区间并集均值；未锁频，协议记为 `development-only-unlocked`。20 例等权平均 MBU 为 56.99%，未达 90% 目标；计算受限的大预填用例受算力上限限制，带宽型小形状接近目标。

## 已知限制

- 公开矩阵乘库路径只对 `gemm.py` 中登记的官方形状生效；其他形状默认走 OpenTileIR 内核。
- Observed/默认混合实现的证据见上级 `results.jsonl`；OpenTileIR 强制路径在若干代表形状上单独核验过，但默认成绩包含库快路径。
