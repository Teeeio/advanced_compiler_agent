# precision — FP8QuantPerTokenGroupFwdOp

**口径：同 dtype（fp8 e4m3）对齐。** NPU 输出反量化后，与"用 kernel 相同 scale 规则与舍入模式"
的 CPU golden 反量化结果逐元素比对；3 次运行取最差，阈值 `0.05`（未改动）。

- 入口：`run.sh`（默认 `CARD=1`；卡 0 实测 92–97°C，超 ≤80°C 门禁）
- 主脚本：`team/lixing/work/landing/fp8_same_dtype_precision.py`
- 根因探针：`team/lixing/work/landing/probe_fp8_rvec_run.py`
- 报告：`team/lixing/work/landing/fp8_precision_report.md`
- 结果：`result.json`

## 当前结论（2026-12-11，用例 kv-index-context-chunk-float16，393216 元素）

| 项 | 值 |
|---|---|
| 3 次 worst（同规则口径） | **7.1429e-2** > 0.05 → `pass: false` |
| 码值完全一致 | 99.9954% ~ 99.9959%（3 次） |
| 差 1 个 code / 差 >1 code | 18/17/16 个 / **0** |
| scale（fp32） | 逐 bit 一致（0 ulp） |
| 设备舍入模式 | 实测 RNE（截断 RZ 假设仅 51.3% 一致） |
| 旧口径（ref_program 除法参考） | 7.14e-2 —— 纯 CPU 上两套参考自己就会产生这个数 |

**根因（实测）**：kernel 的 fp32 `vdiv(448, amax)` 不是正确舍入的，9216 行中 908 行（9.85%）
偏 ±1 ulp；把 CPU golden 的因子换成 kernel 实测因子后，**全部 fp8 code 逐 bit 一致（差异 0）**。
所以残留的 1 个量化步（448 处 32/448 = 1/14）由 ±1 ulp 因子边界翻转 + max 型度量放大而来，
不是实现误差；`>1 code` 的元素为 0。

详见 `result.json` 的 `root_cause` 与报告 §4。

## 待补

- GPU（CUDA 参考机）vs NPU 的同输入同 dtype 比对（本环境无 GPU）。
- MANIFEST 的 `precision.pass / worst / note` 需与 owner 确认判据后同步（当前仍写
  `pass: true, worst: 0.0357`，与旧/新 result.json 均不一致）。
