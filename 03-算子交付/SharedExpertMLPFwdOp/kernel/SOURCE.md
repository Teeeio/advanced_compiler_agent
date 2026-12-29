# Kernel 来源

- 算子：`SharedExpertMLPFwdOp`
- 生效实现（生产报告实际导入）：`tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/moe/shared_expert_mlp`

## 快照文件

| 文件 | 来源 | sha256 |
|---|---|---|
| `kernel/moe/shared_expert_mlp/shared_expert_mlp.py` | `TileOPs/tileops/kernels/moe/shared_expert_mlp/shared_expert_mlp.py` | `fd3dbf3bf7d09d7cb0450a1de4732bb19a38291cd7d7344d2fe6cda682fc05ec` |
| `kernel/moe/shared_expert_mlp/_shared_expert_mlp_fwd_kernels.py` | `TileOPs/tileops/kernels/moe/shared_expert_mlp/_shared_expert_mlp_fwd_kernels.py` | `1ecff5fb0644b6501a6dfd37097d8a1d5cb6333804177f4b98fefb5fcfb78662` |
| `kernel/moe/shared_expert_mlp/shared_expert_mlp_kernel/__init__.py` | `TileOPs/tileops/kernels/moe/shared_expert_mlp/shared_expert_mlp_kernel/__init__.py` | `268387ad0ad639692172e05ae7dcb4d75b7f60df70f695fc09b18214cad99d65` |
| `kernel/moe/shared_expert_mlp/shared_expert_mlp_kernel/_gemm_basic_kernel.py` | `TileOPs/tileops/kernels/moe/shared_expert_mlp/shared_expert_mlp_kernel/_gemm_basic_kernel.py` | `aa7f3a707fd6ac8cb78462403f16e28975cfecba905a9003a18ea65dd8b898dc` |
| `kernel/moe/shared_expert_mlp/shared_expert_mlp_kernel/_silu_mul_fused_kernel.py` | `TileOPs/tileops/kernels/moe/shared_expert_mlp/shared_expert_mlp_kernel/_silu_mul_fused_kernel.py` | `7941ba21fe4b33603fd75e0f42c69acb907daa61b448fe6262a06b5f8ba5af0c` |
| `kernel/moe/shared_expert_mlp/shared_expert_mlp_kernel/splitk_reduce_kernel.py` | `TileOPs/tileops/kernels/moe/shared_expert_mlp/shared_expert_mlp_kernel/splitk_reduce_kernel.py` | `6b2582d4857e760f54ab98f35cb40dc46008a668ececc1fd730c0e9c898732ed` |
| `kernel/moe/shared_expert_mlp/shared_expert_mlp_kernel/perf_opt/__init__.py` | `TileOPs/tileops/kernels/moe/shared_expert_mlp/shared_expert_mlp_kernel/perf_opt/__init__.py` | `a4a2d36ea2f14ea4711b5db46eaf28e36f952618d1d7f958ec4988a42ca2fd9b` |
| `kernel/moe/shared_expert_mlp/shared_expert_mlp_kernel/perf_opt/SharedExpertMLPFwdOp.py` | `TileOPs/tileops/kernels/moe/shared_expert_mlp/shared_expert_mlp_kernel/perf_opt/SharedExpertMLPFwdOp.py` | `11d5443d55a622348cf51be69758192b27ac2110ad35ccf0d77b45224ba4f7c6` |

> 2026-12-28 round 5：`SharedExpertMLPFwdOp.py` 由 `547ff73b…` 更新为 `fd8f4bbd…`
> （`_gemm_nt_program` 两处 down GEMM 输出 `T.copy(c0, C...)` 加 `l2_cache_ctrl="WBH_FV"`；
> 记录见 `perf/opt_log.md`、`perf/perf_records.jsonl`（round 5）、`perf/local_20261228/` 与
> 框架侧 `examples/shared_expert_mlp_perf5/perf_opt/`；回滚备份
> `kernel/history_version/SharedExpertMLPFwdOp_pre_l2_store.py` sha `547ff73b…`）。
>
> 2026-12-28 round 6（MBU 专项）：`SharedExpertMLPFwdOp.py` 由 `fd8f4bbd…` 更新为 `44625cdd…`
> （decode 区 down GEMM N-tile 自动填单波 `_decode_down_bn`，glm45-t32 `down_bn 256→192`、20→27 blocks，
> glm45 中位 37.106→36.374 µs / MBU 80.58→82.20%；记录见 `perf/opt_log.md`（Round 6）、
> `perf/perf_records.jsonl`（round 6 `r8-mbu-downbn-merged`）、`perf/local_20261228/round6_decode_downbn.json`、
> 框架侧 `examples/shared_expert_mlp_perf6/perf_opt/`；回滚备份
> `kernel/history_version/SharedExpertMLPFwdOp_pre_decode_downbn.py` sha `fd8f4bbd…`）。
>
> 2026-12-28 round 7：`SharedExpertMLPFwdOp.py` 由 `44625cdd…` 更新为 `278fbf48…`
> （tiny 区 gate/up `block_n` 尾波对齐规则 `_tiny_gu_bn`: kimi-k2-t1 `block_n=448, gu_ns=2`，tiles 144→83 尾波 4→27；
> `kimi-k2-t1` 交替 A/B 531.655→520.229 µs（−2.15%），MBU 93.19→95.24%；精度 `--level all` 全过；
> 记录见 `perf/opt_log.md`（Round 7）、`perf/perf_records.jsonl`（round 7 `r9-tiny-gu-tail-merged`）、
> `perf/local_20261228/round7_tiny_gu_tail.json`、框架侧 `examples/shared_expert_mlp_perf7/perf_opt/`；
> 回滚备份 `kernel/history_version/SharedExpertMLPFwdOp_pre_tiny_gu.py` sha `44625cdd…`）。
>
> 2026-12-28 round 8：`SharedExpertMLPFwdOp.py` 由 `278fbf48…` 更新为 `430e39c6…`
> （decode 区 gate/up 16 倍数掩码尾块 N-tile 规则 `_decode_gu_bn` + `_gemm_nt_gate_up_tail_program`:
> ds-v3-t32 `ffn=2048` → `block_n=80`（26 blocks，`gu_bk=512/gu_ns=2`），交替 A/B bf16 64.929→63.480 µs
> （−2.23%，MBU 85.67→87.62%）、fp16 64.770→62.961 µs（−2.79%，85.88→88.35%）；精度 `--level all` 全过；
> 记录见 `perf/opt_log.md`（Round 8）、`perf/perf_records.jsonl`（round 8 `r10-decode-gu-tail-merged`）、
> `perf/local_20261228/round8_decode_gu_tail.json`、框架侧 `examples/shared_expert_mlp_perf8/perf_opt/`；
> 回滚备份 `kernel/history_version/SharedExpertMLPFwdOp_pre_decode_gu_tail.py` sha `278fbf48…`）。
>
> 2026-12-28 round 9/10（摸底与 MIX mega-kernel 实测，**无采纳、未改交付件**，仍为 `430e39c6…`）：
> mode=0 跨核屏障 AIV-only 验证通过；双宽度 28 块更慢；MIX mega-kernel 在 glm45 −2.09%（36.807→36.040 µs）
> 但依赖 patched TileLang ScopedMix，t32 mega 因 L1 冲突更慢；kimi-t1 M=1 融合 +19.1% 变慢。
> 详见 `perf/opt_log.md`（Round 9/10）、`perf/local_20261228/round9_probe.json`、`round10_mega_probe.json`。
>
> 2026-12-28 round 11：`SharedExpertMLPFwdOp.py` 由 `430e39c6…` 更新为 `11d5443d…`
> （`_build_silu_mul` 单波 bn 规则：取最小 VL 倍数使 `mt*ceil(N/bn)≤VECTOR_CORES`；kimi-k2-t1 bn 256→384、
> blocks 72→48 单波，silu kernel 3.72→2.91 µs（−22%）；交替 A/B 518.883→517.618 µs（−0.24%），
> MBU 95.488→95.721%；精度 `--level all` 全过；记录见 `perf/opt_log.md`（Round 11）、
> `perf/perf_records.jsonl`（round 11 `r11-silu-bn-merged`）、`perf/local_20261228/round11_silu_bn.json`、
> 框架侧 `examples/shared_expert_mlp_perf11/perf_opt/`；回滚备份
> `kernel/history_version/SharedExpertMLPFwdOp_pre_silu_bn.py` sha `430e39c6…`）。
>
> 2026-12-28 round 12（Stock 自动 Mix 探针 / Memory PMU / 配置小测，**无采纳、未改交付件**，仍为 `11d5443d…`）：
> stock 自动 Mix 可编单 `__mix__` 但跨块全局屏障无合法落点；Memory PMU 显示 decode 实际 MTE2 读流量比声明多
> 11–20%（每块重读 A/ACT）；`gu_bk=320/ns3`、`down_ns=4` 均否决。详见 `perf/opt_log.md`（Round 12）、
> `perf/local_20261228/round12_stock_mix_probe.json`、框架侧 `examples/shared_expert_mlp_perf12/`。
>
> 2026-12-28 round 13（配置筛查 + stock 小改，**无采纳、未改交付件**，仍为 `11d5443d…`）：
> stock 自动 Mix 作用域拆分仍 Fatal；L2Cache PMU 显示 decode A/ACT 读命中率 10.7–18.8%（非 100% L2 命中）；
> 三例新配置与 silupipe/static/unroll/nohint 候选均在噪声带或无收益被否决。详见 `perf/opt_log.md`（Round 13）、
> `perf/local_20261228/round13_probe.json`、框架侧 `examples/shared_expert_mlp_perf13/`。

## TileOPs-ascend950 落点

> 本 PR 只交付 `examples/TileOPs` 的生效件快照与验收数据；`TileOPs-ascend950` 中的落点如果是旧实现/独立实现，**未在本 PR 中替换为 perf_opt 版**。

- 状态：**Op 已有，ascend kernel 缺失**
- 已有：`TileOPs-ascend950/src/tileops/ops/moe/shared_expert_mlp.py`
- 说明：TileOPs-ascend950 已有 Op 与 GPU kernel（src/tileops/kernels/moe/shared_expert_mlp.py），但 kernels/ascend/moe/ 下缺 ascend kernel；该仓落点需单独移植。

- 生产报告：`20261130_065220_980157_SharedExpertMLPFwdOp`