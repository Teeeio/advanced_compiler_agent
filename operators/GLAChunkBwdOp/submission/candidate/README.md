# GLAChunkBwdOp OpenTileIR 候选复现说明

路线：OpenTileIR。算法：分块 GLA 反向，输入 `q,k,v,g,h,do,dht`，输出 `dq,dk,dv,dg`（fp32）。

`gla_chunk_bwd.py` 使用两个 OpenTileIR/Triton 内核：

- `_gla_state_dh_kernel`：同时在前向与反向分支中并发执行逐块状态 `h` 的串行更新和状态梯度 `dh` 的逆序更新，每个 `(b,h)` 一个程序，写入逐块状态工作区。
- `_gla_grads_kernel`：按 `(b,h,chunk)` 并行，一次读取块内输入与状态，计算 `dQ/dK/dG` 的同时融合 `dV`，避免再起一个重复读取块数据的 `dV` 内核。

关键优化：

- 门控指数只保留 `exp(gc)` 与 `exp(gl)`，其余用倒数/相乘复用；`dg` 的反向累积改为“总和减前向包含前缀”，避免昂贵的反向扫描。
- 状态工作区 `hws/dhws` 改用输入 dtype（fp16/bf16），状态搬运与读取流量减半；小块状态乘、非门控矩阵乘以及 `dV` 收缩改用输入精度。
- 门控缩放矩阵乘（`dA@ku`、`dA^T@qg`、`qg@ku^T`）保留 fp32 累加、操作数转 bf16，误差仍在官方逐输出 1% 幅值容差内。

## 依赖与加载

- Ascend950PR_9579；CANN 全组件 9.2.0；Python 3.12.9、torch 2.13.0+cpu、torch_npu 2.13.0.rc1、TileLang 0.1.15；OpenTileIR 编译器需应用 `OPENTILE_COMPILER.md` 中的改动并清理缓存。
- 将本目录加入 `PYTHONPATH`；`opentile_runner.py` 的 `factory(op_name, case)` 传入 `chunk_size/scale/has_initial_state` 并返回 `opentile` 实现。

## 用例、输入与计时口径

官方 8 例（序列长度 2k/4k/8k/16k，bf16/fp16）全部验证通过，最大绝对误差约 8e-5。官方输入构造中 `h` 与 `dht` 由零初始状态前向和零最终状态梯度给出；复验时按工作负载生成输入后把 `h` 与 `dht` 置零，再调用候选（与官方参考只读取 `h[:,0]` 一致）。计时口径：1 GiB 刷洗、预热 3 次、采样 15 次、设备忙碌区间并集均值，未锁频，协议 `development-only-unlocked`。8 例等权平均 MBU 20.91%，平均耗时 353.2 微秒；`train-16k-bfloat16` 约 761.3 微秒，`train-2k-bfloat16` 约 98.2 微秒。未达 90% 目标。

## 已知限制

- 跨块状态递推在 `(b,h)` 上串行，只有 `2*B*H` 个程序并行，仍占约四成耗时；把状态扫描按 V 列拆分、循环流水、exp2 替换均实测更慢或无收益已回退。
- 实现针对 `chunk_size=64, D=64` 的官方配置；其他块大小未验证。
