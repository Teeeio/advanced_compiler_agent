# precision

一手证据：在 NPU 上跑交付实现，对**甲方交付仓自带的**参考实现与判定函数实测（不再引用任务 L0）。

- 脚本：`team/lixing/work/landing/precision_client_ref.py`（可复跑；不改甲方任何代码）
- 参考实现：甲方同文件纯 torch 分解 `prepare_wy_repr_deltanet_torch → compute_w_u_torch → kernel2_deltanet_torch`（含 FLA 默认 `scale=K**-0.5`；与 `deltanet_differentiable_fwd_torch` 逐位一致，QC maxdiff=0）。甲方 `ref_program` 走 `fla.ops.delta_rule.chunk_delta_rule`，本机不可用
- 判定函数：`DeltaNetFwdWorkload.verification` → `inference_verification(bf16, decode=False)`：o/state `assert_close(atol=rtol=1.6e-2)` + `assert_normalized_error ≤ 1e-3`
- 代表 case：`prefill-2k-bfloat16`（bfloat16）
- 取数：3 次独立（seed 1234/1235/1236，每次重新 `gen_inputs()` 并重算参考），取最差
- 结论：**通过** —— 甲方 `verification` 3/3 通过；cos_sim 最差 **0.999991917**（阈值 0.99）
- `numerics.verify()` 完整协议：**N/A** —— 参考在 CPU、被测 op 在 NPU，`verify` 要求两侧同 device；等价判定由 `compare_outputs` 完成，且该 workload 的 evidence 不含负对照

| run | seed | cos_sim | rel_err | max_abs_err | 甲方判定 |
|---|---|---|---|---|---|
| 1 | 1234 | 0.999991924 | 4.019e-03 | 5.740e-04 | PASS |
| 2 | 1235 | 0.999991926 | 4.018e-03 | 4.909e-04 | PASS |
| 3 | 1236 | 0.999991917 | 4.021e-03 | 4.963e-04 | PASS |

> `metric` 只取 `cos_sim`/`rel_err`（MANIFEST 约束）；真正判据是甲方 `verification`，结果见 `client_verification_pass`。
> 说明与限制见 `team/lixing/work/landing/precision_client_ref_report.md`。
