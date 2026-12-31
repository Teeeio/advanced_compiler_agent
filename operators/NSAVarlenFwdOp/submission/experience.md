# NSAVarlenFwdOp · OpenTileIR 经验

## 优化原理

当前实现使用 Triton 内核处理 packed varlen 稀疏块 attention；通过 head 分组和运行时动态 selected 循环减少重复调度与小 T 用例开销。

## 实测结果

官方 `prefill-4x2k-float16`、`prefill-2x4k-float16`、`prefill-noncausal-2x4k-float16`、`prefill-ragged-bfloat16` 四例通过 Verify 全输出检查。本地开发口径平均 MBU 0.931%、MFU 0.242%；本提交仅记录 S2 正确性证据，未按仓库协议采集性能。

## 局限与回退

四例在开发口径下距离 50% 目标仍有差距；曾尝试 MIX tl.dot 分组方案但运行时同步失败，保留当前可验证实现。本算子负责人为 guoyihua；原仓库 OpenTileIR 版本保留在 Git 历史中，本次按负责人安排覆盖。

## 下一步

按仓库协议补测四例并升级 S3，继续评估 head 分组、动态循环与块加载开销。
