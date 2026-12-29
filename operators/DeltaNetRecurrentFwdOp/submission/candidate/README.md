# DeltaNetRecurrentFwdOp OpenTileIR 候选复现说明

路线：OpenTileIR。算法：单步 DeltaNet 递推，读取 `q,k,v,beta,state`，输出 `o` 与更新后 `new_state`（输入类型）。

`deltanet_recurrent.py` 实现两个 OpenTileIR/Triton 内核：

- `_deltanet_recurrent_kernel`：把状态按列拆成 64 列块，每个程序处理一个 `(b,h,列块)`；先发所有加载再做 fp32 计算，减少向量作用域与类型转换开销。
- `_deltanet_recurrent_full_kernel`：整头处理；对 `B*H` 为 32 或 48 的小批量形状以及不能按 64 列整除的形状使用，以取得更好的占用。

## 依赖与加载

- Ascend950PR_9579；CANN 全组件 9.2.0；Python 3.12.9、torch 2.13.0+cpu、torch_npu 2.13.0.rc1、TileLang 0.1.15；OpenTileIR 编译器需应用 `OPENTILE_COMPILER.md` 中的改动并清理缓存。
- 将本目录加入 `PYTHONPATH`；`opentile_runner.py` 的 `factory(op_name, case)` 返回 `opentile` 标签实现。

## 用例与计时口径

官方 8 例全部验证通过（最大绝对误差为 0）。计时：1 GiB 刷洗、预热 3 次、采样 15 次、设备忙碌区间并集均值，未锁频，协议 `development-only-unlocked`。8 例等权平均 MBU 42.84%，未达 90% 目标；大 batch 用例已达约 67%~75%，小 batch 受固定启动开销限制。

## 已知限制

- `B=1` 的 5 个小形状耗时在 3~7 微秒量级，接近启动/固定开销，继续优化的空间主要在大 batch 访存效率。
