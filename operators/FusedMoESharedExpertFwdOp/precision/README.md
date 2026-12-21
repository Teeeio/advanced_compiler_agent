# precision

一手证据：在 NPU 上跑交付实现，对**甲方交付仓自带的**参考实现与判定函数实测（不再引用任务 L0）。

- 脚本：`team/lixing/work/landing/precision_client_ref.py`（可复跑；不改甲方任何代码）
- 参考实现：甲方 `workloads/moe.py::FusedMoESharedExpertWorkload.ref_program`（shared + routed）
- 判定函数：`FusedMoESharedExpertWorkload.verification` → `routed_verification`：atol=rtol=1e-2 + 归一化平方误差 ≤1e-4（相近路由按可接受集校验）
- 代表 case：`glm45-t1-bfloat16`（bfloat16）
- 取数：3 次独立（seed 1234/1235/1236，每次重新 `gen_inputs()` 并重算参考），取最差
- 结论：**通过** —— 甲方 `verification` 3/3 通过；rel_err 最差 **4.002e-03**（阈值 0.01）
- `numerics.verify()` 完整协议：**pass**（2/2 输出，max_abs_err=1.221e-04，负对照 1 个均被正确拒绝）

| run | seed | cos_sim | rel_err | max_abs_err | 甲方判定 |
|---|---|---|---|---|---|
| 1 | 1234 | 0.999992006 | 4.002e-03 | 1.221e-04 | PASS |
| 2 | 1235 | 0.999992055 | 3.988e-03 | 2.441e-04 | PASS |
| 3 | 1236 | 0.999992440 | 3.892e-03 | 1.221e-04 | PASS |

> `metric` 只取 `cos_sim`/`rel_err`（MANIFEST 约束）；真正判据是甲方 `verification`，结果见 `client_verification_pass`。
> 说明与限制见 `team/lixing/work/landing/precision_client_ref_report.md`。
