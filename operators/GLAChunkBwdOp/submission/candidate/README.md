# GLAChunkBwdOp OpenTileIR 候选复现说明

路线：OpenTileIR。算法：分块 GLA 反向，输入 `q,k,v,g,h,do,dht`，输出 `dq,dk,dv,dg`（fp32）。

`gla_chunk_bwd.py` 使用三个 OpenTileIR/Triton 内核：

- `_gla_state_dh_kernel`：同时在地块上并发执行前向状态 `h` 的串行更新与反向状态 `dh` 的逆序更新，每个 `(b,h)` 一个程序，写入逐块状态工作区。
- `_gla_dqdkdg_kernel`：按 `(b,h,chunk)` 并行，读取分块状态，计算块内注意力、梯度、门控累积和 `dq/dk/dg`。
- `_gla_dv_kernel`：按块计算 `dv`。

内核使用显式标量行步长以生成整块二维搬运；`tl.cumsum` 采用宽度 64 的块内扫描。

## 依赖与加载

- Ascend950PR_9579；CANN 全组件 9.2.0；Python 3.12.9、torch 2.13.0+cpu、torch_npu 2.13.0.rc1、TileLang 0.1.15；OpenTileIR 编译器需应用 `OPENTILE_COMPILER.md` 中的改动并清理缓存。
- 将本目录加入 `PYTHONPATH`；`opentile_runner.py` 的 `factory(op_name, case)` 传入 `chunk_size/scale/has_initial_state` 并返回 `opentile` 实现。

## 用例、输入与计时口径

官方 8 例（序列长度 2k/4k/8k/16k，bf16/fp16）全部验证通过。官方输入构造中 `h` 与 `dht` 由零初始状态前向和零最终状态梯度给出；复验时按工作负载生成输入后把 `h` 与 `dht` 置零，再调用候选（与官方参考只读取 `h[:,0]` 一致）。计时口径：1 GiB 刷洗、预热 3 次、采样 15 次、设备忙碌区间并集均值，未锁频，协议 `development-only-unlocked`。8 例等权平均 MBU 9.67%，未达 90% 目标。

## 已知限制

- 跨块状态递推在 `(b,h)` 上串行，只有 `2*B*H` 个程序并行；曾尝试两级分组扫描，但因前缀修正步骤额外开销更大已回退。
- 实现针对 `chunk_size=64, D=64` 的官方配置；其他块大小未验证。
