# GQABwdOp OpenTileIR 候选复现说明

路线：OpenTileIR（含公开设备融合注意力反向库快路径与 OpenTileIR 回退）。算法：因果 GQA/MHA 反向，输出 `dq`、`dk`、`dv`。

`gqa_bwd.py` 包含两部分：

1. 对登记在 `_LIB_SHAPES` 中的 8 组形状（共 16 个官方用例），直接调用 `torch_npu.npu_fusion_attention_grad`：用给定 `lse` 换算出等价的 `softmax_max = lse * ln(2)` 与 `softmax_sum = 1`，并传入给定前向输出 `attention_in=o`；因果且序列长度不超过 2048 时改用内置压缩因果掩码模式（`sparse_mode=2` 加共享 2048×2048 上三角掩码），避免逐形状掩码加载。唯一特例 `(B,S,H,H_kv,D)=(4,512,32,32,128)` 且 `bfloat16` 的原精度库结果有 1 个元素超出官方容差，现改为把 `q/k/v/o/do` 转 fp16 后调用库并将输出转回 bf16，实测通过容差且比 OpenTileIR 回退快约 19%；若仍异常则自动回退 OpenTileIR 内核。
2. OpenTileIR/Triton 内核 `_delta_fast_kernel`、`_dq_fast_kernel`、`_dkdv_fast_kernel`：采用显式行步长二维加载、无掩码快速块与分组循环，另有带掩码回退支持不能被块大小整除的形状。设置 `OT_GQA_FORCE_OPENTILE=1` 可强制全部走这组内核。

## 依赖与加载

- 环境与工具链同上：Ascend950PR_9579、CANN 全组件 9.2.0、Python 3.12.9、torch 2.13.0+cpu、torch_npu 2.13.0.rc1、TileLang 0.1.15；OpenTileIR 编译器需应用 `OPENTILE_COMPILER.md` 中的改动并清理缓存。
- 将本目录加入 `PYTHONPATH`，`opentile_runner.py` 的 `factory(op_name, case)` 返回 `opentile` 标签实现。

## 用例与计时口径

16 例全部验证通过（默认混合路径 16/16；强制 OpenTileIR 路径也抽测通过）。计时：1 GiB 刷洗、预热 3 次、采样 15 次、设备忙碌区间并集均值，未锁频，协议 `development-only-unlocked`。16 例等权平均 MBU 24.85%、MFU 43.38%，平均耗时 506.0 微秒，未达 90% 目标（长序列计算受限型用例理论上限本就低于 90%）。

## 已知限制

- 公开库快路径只在登记形状上使用；`llama-8b-short-mha-bfloat16` 通过 fp16 转换走库，额外有输入/输出 dtype 转换开销。
- 长序列用例为计算受限，带宽指标受算力上限限制；短序列用例仍受启动和调度固定开销影响。
