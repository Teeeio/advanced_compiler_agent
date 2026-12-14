# precision

一手证据：在 NPU 上跑交付实现，对**甲方交付仓自带的**参考实现与判定函数实测（不再引用任务 L0）。

- 脚本：`team/lixing/work/landing/precision_client_ref.py`（可复跑；不改甲方任何代码）
- 参考实现：甲方 `workloads/attention/gqa/dense.py::GQADenseDecodeWorkload.ref_program`（FP32）
- 判定函数：`GQADenseDecodeWorkload.verification` → `dense_gqa_verification(float16)` → `Exact(rtol=atol=1e-3)`
- 代表 case：`qwen3-30b-1k-float16`（float16）
- 取数：3 次独立（seed 1234/1235/1236，每次重新 `gen_inputs()` 并重算参考），取最差
- 结论：**通过** —— 甲方 `verification` 3/3 通过；cos_sim 最差 **1.000000000**（阈值 0.99）
- `numerics.verify()` 完整协议：**pass**（1/1 输出，max_abs_err=3.052e-05，负对照 0 个均被正确拒绝）

| run | seed | cos_sim | rel_err | max_abs_err | 甲方判定 |
|---|---|---|---|---|---|
| 1 | 1234 | 1.000000000 | 1.523e-05 | 3.052e-05 | PASS |
| 2 | 1235 | 1.000000000 | 2.143e-05 | 6.104e-05 | PASS |
| 3 | 1236 | 1.000000000 | 1.913e-05 | 6.104e-05 | PASS |

> `metric` 只取 `cos_sim`/`rel_err`（MANIFEST 约束）；真正判据是甲方 `verification`，结果见 `client_verification_pass`。
> 说明与限制见 `team/lixing/work/landing/precision_client_ref_report.md`。
