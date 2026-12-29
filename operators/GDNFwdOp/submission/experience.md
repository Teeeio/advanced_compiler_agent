## 优化原理

`GDNFwdOp` 为 Gated DeltaNet forward（prefill/decode/varlen），当前 12-07 版链路由 `gdn_pipeline_vector64.py` → `gdn_chunked_vector64.py`，内部组合 pack（64 宽向量打包）→ inverse（64×64 Gram 求逆，含 compact/group-reuse 变体）→ weighted WU → states/输出。有效改动：① 4 个 chunked kernel 的 block grid 由硬编码 32/64 改为按设备 `vector_core_num`（本机 56），消除 inverse/wu 只用 32/56 核与 pack 第二波 8 block 的问题；② states 的 V 向 tile 在 B·HV≥16 时取 128；③ pack/inverse/wu 的中间 tensor 按 stream 预分配复用，减少 host 分配与 events 间隙。

## 实测结果

历史开发口径（旧峰值，bench5，卡 5，5 次重复，12-07，仅覆盖 11/278 个 manifest 用例）：11 例平均 MFU events **3.132%** / cont **3.945%**（原 2.381% / 2.961%，+31.5% / +33.2%），MBU events **9.811%** / cont **13.033%**。代表用例 prefill-32k events 4.149%→5.793%（1.40×），prefill-4k 等 prefill 逐例 1.11–1.43×；decode-b8 22.67% 持平。正确性：pytest 11 passed / 49 skipped；prefill-4k out 3.8e-6 / state 1.5e-5。对照基线为库内 v0.1.0 实现。

## 局限与回退

- 仅覆盖 11/278 例（8 个 prefill/decode 中 7 个 prefill 因参考实现使用 float64 matmul 在 NPU 不支持而 verified=false，属参考限制）。
- 否认的路线：C=128 chunk、fp16 求解、16×16 分块求解、合并投影 GEMM、段间/多流流水、inverse+wu 融合（逐位一致但慢 18%），均未采用。
- 未按新 3/15/1 GiB 协议复测；新口径下 278 例等权均值的分母和覆盖要求需重新评估，不能沿用 11 例结果申报 S3/S4。

## 下一步

按冻结用例清单先验证并计时 decode-b1-bfloat16、prefill-4k-float16、varlen-4x1k-bfloat16，确认 layout/注入口径；随后分批覆盖 q35-397b tp1/2/4/8 与 prefill/decode 各组，未测行明确写 unmeasured 原因。

---

本提交为 S1（仅代码候选，未附本轮官方协议实测）。以上历史数据仅用于版本选择与追溯。
