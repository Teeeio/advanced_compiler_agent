# GQADenseBwdOp 源码

- 当前实现：`advanced_compiler_agent` 分支 `feat/op-GQADenseBwdOp-duanyingjun`（2026-12-21）中的
  `gqa_dense_bwd_impl.py`（c87_final），在 liqianrui 的 C75 实现（`d087f67fab78cf3278dde26f7d66d47cc6197a6a`）
  基础上只改内核主体；公共 Op、Kernel 注册包装与 GPU 公共契约未改。
- 迁移基线：`7431a58ecb83f3101344b8627e7d99bb70cca160`。
- 当前文件哈希见 `source_hashes.json`（wrapper 与 ops 文件与 12-10 基线相同，仅 impl 更新）。

实际运行路径位于仓库的 `TileOPs-ascend950/`：

| 文件 | 用途 |
|---|---|
| `src/tileops/ops/attention/gqa/dense_bwd.py` | 公共 Op、参数和 KernelInterface 调用（未改） |
| `src/tileops/kernels/ascend/attention/gqa_dense_bwd.py` | Ascend 实现注册及 C75/通用路径选择（未改） |
| `src/tileops/kernels/ascend/attention/gqa_dense_bwd_impl.py` | TileLang 内核主体（c87_final 更新） |
| `src/tileops/kernels/attention/call_spec.py` | 独立的自然对数 LSE backward 接口 |
| `src/tileops/manifest/spec/attention.yaml` | 公共签名、16 个正式用例、Roofline 公式 |
| `workloads/attention/gqa/dense_bwd.py` | 输入、FP32 数学参考、统一数值规则 |
| `tests/ops/test_gqa_dense_bwd.py` | 正确性及边界路径（20 passed） |
| `benchmarks/ops/bench_gqa_dense_bwd.py` | 与现有 GQABwdOp 的同输入 NPU 对照 |

## 12-21 内核改动（c87_final）

1. GQA staged 与 MHA 短序列 group128：
   - score / dP 的 L0C→UB 拷贝由 M-split 改为 **N-split 双目标 copy**，AIV0/1 各负责 64 个
     query 列（`tile=128, rows=64`）；UB→L1 用 N-split software dual_copy 还原成同一逻辑
     `[key, query]` L1 矩阵，Stage1 的 dK/dV/dQ GEMM 保持原样。
   - inline delta 计算随 N-split 只加载各自 64 个 query 行，AIV MTE2 与向量工作量减半；
     向量 FMA 用 `vld NORM + vcvt(part=0/1)` 读取 128 个 fp16，减少 2 条 load 指令/行。
   - softmax VF 对非对角 tile（causal `j > own_tile`）走无 mask 分支，仅对角 tile 做
     causal mask 计算；prob/deriv 仍用 compact NZ + `vpack` + `vsstb` 直写 UB。
   - bf16 GQA 关闭 `correct_dk` 低阶残差 GEMM（回归容差内，消掉约 12% 额外 MAC）。
   - 短序列 MHA（group128）取消 `group<3` 的迭代 padding 与 active mask，直接以
     `useful_iterations` 作为 `T.Pipelined` 行程。
2. 核心负载均衡：按每个逻辑块权重做 LPT，并对 gcd 下界未达的多项式权重做带上界的随机化
   打包搜索（主要修正 70b-long 的 320→312 迭代/核）。
3. long MHA 的 `_backward_mha_global_delta` 保持 C75 原实现（实测 N-split 改写无收益，
   已回退以避免回归）。

## 12-21 实测（同进程交替 A/B profiler 净设备时间，Ascend950PR 卡 5，非锁频诊断）

- 16 例平均 MFU **62.61% → 64.68%**（官方归档 C75 62.22%）；加权 MFU **71.30% → 73.76%**；
  平均有效 MBU 38.61% → 40.28%。
- 主要提升：70b-long-bf16 76.75→88.85%、70b-long-fp16 85.94→88.94%、
  8b-short-bf16 50.82→56.30%、8b-long-bf16 76.97→81.71%、70b-short-mha 42.2→45.1%、
  8b-short-mha 42.8→45.4%；long MHA 持平（0.999–1.002×）。
- 20/20 正确性通过（pytest 20 passed in 61.43s；16 formal + 4 irregular）。
