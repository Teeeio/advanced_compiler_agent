# FP8LightningIndexerFwdOp

[项目进度](../README.md) · [提交材料 afae6b9d](https://github.com/Teeeio/advanced_compiler_agent/tree/afae6b9d5a19f4fcd0d9ac793513d4dbab8b4c5f/operators/FP8LightningIndexerFwdOp/submission) · 2026-12-31

[![FP8LightningIndexerFwdOp · MFU 与用例覆盖](../versions/FP8LightningIndexerFwdOp/afae6b9d5a19f4fcd0d9ac793513d4dbab8b4c5f.svg)](../versions/FP8LightningIndexerFwdOp/afae6b9d5a19f4fcd0d9ac793513d4dbab8b4c5f.svg)

**自动摘录**　本轮　沿用旧仓 #48 的 C971 分块、四级流水和缩放复用 · 下一步　分离清零、缩放和乘加时间，在短上下文与解码输入上对照分块策略

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S4 验收候选 · 待正式验收** · 负责人 liqianrui · AscendNPU-IR

**本轮验证**　共 18 例，正确性通过 18 例。

**平均 MFU 110.390%**，相对 90% 目标的余量为 20.390 个百分点。建议同条件复测，确认波动是否会影响结论。

已测 18 例中，12 例的 MFU 达到 90%。最低的两例依次为 `chunk-prefill-bfloat16`（2.803%）、`chunk-prefill-float8_e4m3fn`（2.930%）。

**下一步**　分离清零、缩放和乘加时间，在短上下文与解码输入上对照分块策略。

**提交说明**　沿用旧仓 #48 的 C971 分块、四级流水和缩放复用。以查询分组复用比例因子面板，融合键符号调整和缩放绝对值提取。18/18 例通过全部输出及输入保护检查。等权平均 MFU 110.390%，其中 12 例达到 90%。

[本路线历史最佳 110.390%](https://github.com/Teeeio/advanced_compiler_agent/commit/afae6b9d5a19f4fcd0d9ac793513d4dbab8b4c5f)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MFU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 17/17 · MFU 116.464%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `chunk-prefill-bfloat16` | clean_logits=True · cu_seqlen_ke 8192 int32 · cu_seqlen_ks 8192 int32 · index_k 1×32768×1×64 bfloat16 · index_q 1×8192×32×64 bfloat16 · logits 1×8192×32768×1 float32 · weights 8192×32 float32 | 8.458 | tileops | 830.202 | 2.803% | -87.197 |
| `chunk-prefill-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 8192 int32 · cu_seqlen_ks 8192 int32 · index_k 1×32768×1×64 float8_e4m3fn · index_q 1×8192×32×64 float8_e4m3fn · logits 1×8192×32768×1 float32 · weights 8192×32 float32 | 6 | tileops | 794.388 | 2.930% | -87.070 |
| `chunk-prefill-kscale-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 8192 int32 · cu_seqlen_ks 8192 int32 · index_k 1×32768×1×64 float8_e4m3fn · index_k_scale 1×32768×1 float32 · index_q 1×8192×32×64 float8_e4m3fn · logits 1×8192×32768×1 float32 · weights 8192×32 float32 | 0.0001144 | tileops | 752.491 | 3.093% | -86.907 |
| `context-chunk-bfloat16` | clean_logits=True · cu_seqlen_ke 3072 int32 · cu_seqlen_ks 3072 int32 · index_k 1×8192×1×64 bfloat16 · index_q 1×3072×32×64 bfloat16 · logits 1×3072×8192×1 float32 · weights 3072×32 float32 | 8.786 | tileops | 375.777 | 60.273% | -29.727 |
| `index-q2048-ctx131072-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×131072×1×128 float8_e4m3fn · index_k_scale 1×131072×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×131072×1 float32 · weights 2048×64 float32 | 0.000267 | tileops | 7775.770 | 150.017% | +60.017 |
| `index-q2048-ctx16384-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×16384×1×128 float8_e4m3fn · index_k_scale 1×16384×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×16384×1 float32 · weights 2048×64 float32 | 0.0001907 | tileops | 847.757 | 162.522% | +72.522 |
| `index-q2048-ctx32768-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×32768×1×128 float8_e4m3fn · index_k_scale 1×32768×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×32768×1 float32 · weights 2048×64 float32 | 0.0002174 | tileops | 1811.631 | 157.172% | +67.172 |
| `index-q2048-ctx4096-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×4096×1×128 float8_e4m3fn · index_k_scale 1×4096×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×4096×1 float32 · weights 2048×64 float32 | 0.000206 | tileops | 183.620 | 150.090% | +60.090 |
| `index-q2048-ctx65536-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×65536×1×128 float8_e4m3fn · index_k_scale 1×65536×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×65536×1 float32 · weights 2048×64 float32 | 0.0002213 | tileops | 3873.893 | 149.374% | +59.374 |
| `index-q2048-ctx8192-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×8192×1×128 float8_e4m3fn · index_k_scale 1×8192×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×8192×1 float32 · weights 2048×64 float32 | 0.0001755 | tileops | 398.736 | 161.258% | +71.258 |
| `index-q4096-ctx131072-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×131072×1×128 float8_e4m3fn · index_k_scale 1×131072×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×131072×1 float32 · weights 4096×64 float32 | 0.000267 | tileops | 14139.679 | 163.697% | +73.697 |
| `index-q4096-ctx16384-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×16384×1×128 float8_e4m3fn · index_k_scale 1×16384×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×16384×1 float32 · weights 4096×64 float32 | 0.0001984 | tileops | 1605.497 | 160.192% | +70.192 |
| `index-q4096-ctx32768-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×32768×1×128 float8_e4m3fn · index_k_scale 1×32768×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×32768×1 float32 · weights 4096×64 float32 | 0.0002441 | tileops | 3407.924 | 161.713% | +71.713 |
| `index-q4096-ctx4096-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×4096×1×128 float8_e4m3fn · index_k_scale 1×4096×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×4096×1 float32 · weights 4096×64 float32 | 0.0002403 | tileops | 249.261 | 147.431% | +57.431 |
| `index-q4096-ctx65536-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×65536×1×128 float8_e4m3fn · index_k_scale 1×65536×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×65536×1 float32 · weights 4096×64 float32 | 0.0002289 | tileops | 7004.102 | 162.611% | +72.611 |
| `index-q4096-ctx8192-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×8192×1×128 float8_e4m3fn · index_k_scale 1×8192×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×8192×1 float32 · weights 4096×64 float32 | 0.0001984 | tileops | 680.965 | 161.871% | +71.871 |
| `short-prefill-bfloat16` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×2048×1×64 bfloat16 · index_q 1×2048×32×64 bfloat16 · logits 1×2048×2048×1 float32 · weights 2048×32 float32 | 9.076 | tileops | 101.739 | 22.843% | -67.157 |

### DeepSeek-V3.2 · 性能已测 1/1 · MFU 7.123%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v32-decode-b1-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 1 int32 · cu_seqlen_ks 1 int32 · index_k 1×16384×1×128 float8_e4m3fn · index_k_scale 1×16384×1 float32 · index_q 1×1×64×128 float8_e4m3fn · logits 1×1×16384×1 float32 · weights 1×64 float32 | 0.0001068 | tileops | 10.074 | 7.123% | -82.877 |

## 提交者的分析与经验

### FP8LightningIndexerFwdOp · AscendNPU-IR

### 优化原理

沿用旧仓 #48 的 C971 分块、四级流水和缩放复用。以查询分组复用比例因子面板，融合键符号调整和缩放绝对值提取。 新仓 #118 的 C18 为早期迁移版。本轮按 catalog 的原登记人 liqianrui 补交 #48。

### 实测结果

18/18 例通过全部输出及输入保护检查。等权平均 MFU 110.390%，其中 12 例达到 90%。最低为 chunk-prefill-bfloat16（2.803%），最高为 index-q4096-ctx131072-float8_e4m3fn（163.697%）。

| case_id | 平均 μs | MFU | 有效 MBU | 最大绝对误差 |
|---|---:|---:|---:|---:|
| chunk-prefill-bfloat16 | 830.202 | 2.803% | 83.760% | 8.458145141601562 |
| chunk-prefill-float8_e4m3fn | 794.388 | 2.930% | 86.051% | 6.000432968139648 |
| chunk-prefill-kscale-float8_e4m3fn | 752.491 | 3.093% | 90.853% | 0.00011444091796875 |
| short-prefill-bfloat16 | 101.739 | 22.843% | 15.792% | 9.075836181640625 |
| context-chunk-bfloat16 | 375.777 | 60.273% | 19.079% | 8.78622817993164 |
| index-q2048-ctx4096-float8_e4m3fn | 183.620 | 150.090% | 17.500% | 0.00020599365234375 |
| index-q2048-ctx8192-float8_e4m3fn | 398.736 | 161.258% | 13.403% | 0.00017547607421875 |
| index-q2048-ctx16384-float8_e4m3fn | 847.757 | 162.522% | 11.331% | 0.00019073486328125 |
| index-q2048-ctx32768-float8_e4m3fn | 1811.631 | 157.172% | 10.008% | 0.000217437744140625 |
| index-q2048-ctx65536-float8_e4m3fn | 3873.893 | 149.374% | 9.081% | 0.00022125244140625 |
| index-q2048-ctx131072-float8_e4m3fn | 7775.770 | 150.017% | 8.909% | 0.00026702880859375 |
| index-q4096-ctx4096-float8_e4m3fn | 249.261 | 147.431% | 25.647% | 0.000240325927734375 |
| index-q4096-ctx8192-float8_e4m3fn | 680.965 | 161.871% | 15.597% | 0.0001983642578125 |
| index-q4096-ctx16384-float8_e4m3fn | 1605.497 | 160.192% | 11.882% | 0.0001983642578125 |
| index-q4096-ctx32768-float8_e4m3fn | 3407.924 | 161.713% | 10.561% | 0.000244140625 |
| index-q4096-ctx65536-float8_e4m3fn | 7004.102 | 162.611% | 9.968% | 0.0002288818359375 |
| index-q4096-ctx131072-float8_e4m3fn | 14139.679 | 163.697% | 9.722% | 0.00026702880859375 |
| ds-v32-decode-b1-float8_e4m3fn | 10.074 | 7.123% | 13.876% | 0.0001068115234375 |

按官方用例和种子对照 PyTorch NPU 参考。预热 3 次，每次调用前在计时窗口外冲刷 1 GiB，保留 15 次 FFTS 设备区间并集。各例用算术平均时延计算双指标，再对用例等权平均。固定分母为 378.4704 TFLOP/s 与 1.6 TB/s。有效 MBU 使用逻辑字节，包含可能由缓存承担的访问。

### 局限与回退

清零和低并发的开销对短请求尤其明显。FP8 按目录固定的 378.4704 TFLOP/s 计分，部分值可超过 100%，不能据此推断物理利用率。 采用平台默认频率，按 S4 开发口径统计。 表中保留全部低于目标的输入。旧口径记录仅用于追溯，见[原实现与变更](https://github.com/xiaolv-667/advanced_compiler_agent/pull/48)。

### 下一步

分离清零、缩放和乘加时间，在短上下文与解码输入上对照分块策略。
