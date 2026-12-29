# MoEPostPermuteFwdOp OpenTileIR 候选复现说明

路线：OpenTileIR。算法：后置重排加权归约，每行输出取 `K` 个专家输出行按 `topk_weights` 加权求和，支持指定输出类型与 `epilogue.routed_scaling_factor`。

`moe_post_permute.py` 实现 OpenTileIR/Triton 内核 `_post_permute_kernel`：每个程序处理一个输出 token 的一段隐藏维，`K` 路循环静态展开；当隐藏维能被块大小整除时走无掩码分支，否则走带掩码分支。

## 依赖与加载

- Ascend950PR_9579；CANN 全组件 9.2.0；Python 3.12.9、torch 2.13.0+cpu、torch_npu 2.13.0.rc1、TileLang 0.1.15；OpenTileIR 编译器需应用 `OPENTILE_COMPILER.md` 中的改动并清理缓存。
- 将本目录加入 `PYTHONPATH`；`opentile_runner.py` 的 `factory(op_name, case)` 传入 `out_dtype` 与 `epilogue` 并返回 `opentile` 标签实现。

## 用例与计时口径

官方 9 例全部验证通过（最大绝对误差 0）。计时：1 GiB 刷洗、预热 3 次、采样 15 次、设备忙碌区间并集均值，未锁频，协议 `development-only-unlocked`。9 例等权平均 MBU 18.19%，未达 90% 目标；`ds-v3-ep8-t100-*` 约 75%，小形状受微秒级启动开销限制。

## 已知限制

- 小形状（`decode-t32-*`、`qwen3-30b-ep8-b1`）只有 2 微秒左右，启动固定开销决定指标下限；预填充条带 4~5 微秒。
- 输入被假设为连续内存布局，非连续布局需调用方先整理。
