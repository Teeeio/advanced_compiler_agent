# RoPEFwdOp

[项目进度](../README.md) · [提交材料 6f675b04](https://github.com/Teeeio/advanced_compiler_agent/tree/6f675b0490b90a4ddf636415f97a9f71bb39355a/operators/RoPEFwdOp/submission) · 2026-12-31

[![RoPEFwdOp · MBU 与用例覆盖](../versions/RoPEFwdOp/6f675b0490b90a4ddf636415f97a9f71bb39355a.svg)](../versions/RoPEFwdOp/6f675b0490b90a4ddf636415f97a9f71bb39355a.svg)

**自动摘录**　本轮　Round 11 同卡复测。7/7 例正确、35 次计时，旧口径平均 MBU 91.729%。 · 下一步　准备正式验收的 GPU 同输入对照与锁频复测

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S4 验收候选 · 待正式验收** · 负责人 lvpanhao · AscendNPU-IR · 用例版本 `rope-round11`

**本轮验证**　共 7 例，正确性通过 7 例。

**平均 MBU 91.729%**，相对 90% 目标的余量为 1.729 个百分点。建议同条件复测，确认波动是否会影响结论。

已测 7 例中，4 例的 MBU 达到 90%。最低的两例依次为 `gptj-6b-decode-b32-float16`（18.990%）、`llama3-8b-decode-b64-bfloat16`（21.089%）。

**下一步**　准备正式验收的 GPU 同输入对照与锁频复测。

**提交说明**　Round 11 同卡复测。7/7 例正确、35 次计时，旧口径平均 MBU 91.729%。

[同路线同用例历史最佳 91.729%](https://github.com/Teeeio/advanced_compiler_agent/commit/6f675b0490b90a4ddf636415f97a9f71bb39355a)

## 逐例记录

开发记录每例取样本耗时的中位数，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### Llama 3 8B · 性能已测 4/4 · MBU 105.302%

| 旧交付用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama3-8b-decode-b64-bfloat16` | positions_shape=[64] · query_shape=[64, 4096] · key_shape=[64, 1024] · head_size=128 · rotary_dim=128 · max_position_embeddings=8192 · base=500000.0 · is_neox_style=True · dtype=bfloat16 · position_dtype=int64 | 0 | ascend | 3.886 | 21.089% | -68.911 |
| `llama3-8b-prefill-4k-bfloat16` | positions_shape=[4096] · query_shape=[4096, 4096] · key_shape=[4096, 1024] · head_size=128 · rotary_dim=128 · max_position_embeddings=8192 · base=500000.0 · is_neox_style=True · dtype=bfloat16 · position_dtype=int64 | 0 | ascend | 41.512 | 126.347% | +36.347 |
| `llama3-8b-prefill-4k-float16` | positions_shape=[4096] · query_shape=[4096, 4096] · key_shape=[4096, 1024] · head_size=128 · rotary_dim=128 · max_position_embeddings=8192 · base=500000.0 · is_neox_style=True · dtype=float16 · position_dtype=int64 | 0 | ascend | 41.293 | 127.017% | +37.017 |
| `llama3-8b-b2-2k-float32` | positions_shape=[2, 2048] · query_shape=[2, 2048, 4096] · key_shape=[2, 2048, 1024] · head_size=128 · rotary_dim=128 · max_position_embeddings=8192 · base=500000.0 · is_neox_style=True · dtype=float32 · position_dtype=int64 | 0 | ascend | 71.466 | 146.752% | +56.752 |

### GPT-J 6B · 性能已测 2/2 · MBU 69.067%

| 旧交付用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gptj-6b-prefill-float16` | positions_shape=[2048] · query_shape=[2048, 4096] · key_shape=[2048, 4096] · head_size=256 · rotary_dim=64 · max_position_embeddings=2048 · base=10000.0 · is_neox_style=False · dtype=float16 · position_dtype=int64 | 0 | ascend | 35.212 | 119.145% | +29.145 |
| `gptj-6b-decode-b32-float16` | positions_shape=[32] · query_shape=[32, 4096] · key_shape=[32, 4096] · head_size=256 · rotary_dim=64 · max_position_embeddings=2048 · base=10000.0 · is_neox_style=False · dtype=float16 · position_dtype=int64 | 0 | ascend | 3.452 | 18.990% | -71.010 |

### Phi-2 · 性能已测 1/1 · MBU 82.762%

| 旧交付用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `phi-2-query-only-bfloat16` | positions_shape=[1000] · query_shape=[1000, 2560] · head_size=80 · rotary_dim=32 · max_position_embeddings=2048 · base=10000.0 · is_neox_style=True · dtype=bfloat16 · position_dtype=int32 | 0 | ascend | 7.736 | 82.762% | -7.238 |

## 提交者的分析与经验

### RoPE Round 11 补交

### 优化原理

输入读取使用 `NOTALLOC_KEEP`，输出写回使用 `WBH_FV`。四类形状分别调整分块步长，降低短序列启动和长序列搬运开销。

### 实测结果

Ascend950PR_9579 上使用同一候选、同卡和种子 0，7/7 例全部输出通过正确性，35 个样本按旧口径复算平均 MBU **91.729%**。
最高为 `llama3-8b-b2-2k-float32` **146.752%**，最低为 `gptj-6b-decode-b32-float16` **18.990%**。

### 局限与回退

小 decode 用例仍受单次调用开销影响。高于 100% 的单项为按声明字节和峰值折算的名义 MBU，需结合缓存理解。
本次环境和逐例结果随提交保存，正式验收另按项目口径取得证据。历史 S3 版本保留在 Git 历史。

### 下一步

按正式验收流程补齐 GPU 同输入对照和锁频复测，关注 decode 用例。
