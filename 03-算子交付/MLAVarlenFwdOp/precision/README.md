# precision

一手证据：在 NPU 上跑交付实现，对**甲方交付仓自带的**参考实现与判定函数实测（不再引用任务 L0）。

- 脚本：`team/lixing/work/landing/precision_client_ref.py`（可复跑；不改甲方任何代码）
- 参考实现：甲方 `workloads/attention/mla.py::mla_varlen_reference`（设备上 FP32）
- 判定函数：`MLAVarlenWorkload.verification` → Custom：o `assert_close(atol=rtol=2e-2)`、lse `assert_close(atol=rtol=2e-3)`（bf16）
- 代表 case：`kimi-k2-4x8k-bfloat16`（bfloat16）
- 取数：3 次独立（seed 1234/1235/1236，每次重新 `gen_inputs()` 并重算参考），取最差
- 结论：**通过** —— 甲方 `verification` 3/3 通过；cos_sim 最差 **0.999999278**（阈值 0.99）
- `numerics.verify()` 完整协议：**pass**（2/2 输出，max_abs_err=1.562e-02，负对照 0 个均被正确拒绝）

| run | seed | cos_sim | rel_err | max_abs_err | 甲方判定 |
|---|---|---|---|---|---|
| 1 | 1234 | 0.999999280 | 1.200e-03 | 1.562e-02 | PASS |
| 2 | 1235 | 0.999999279 | 1.201e-03 | 1.562e-02 | PASS |
| 3 | 1236 | 0.999999278 | 1.202e-03 | 1.562e-02 | PASS |

> `metric` 只取 `cos_sim`/`rel_err`（MANIFEST 约束）；真正判据是甲方 `verification`，结果见 `client_verification_pass`。
> 说明与限制见 `team/lixing/work/landing/precision_client_ref_report.md`。
