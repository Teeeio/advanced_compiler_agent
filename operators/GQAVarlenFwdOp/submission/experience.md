# GQAVarlenFwdOp · S3 优化收尾经验（fanfangfei，2026-12-27 卡 4；第三轮 2026-12-28 卡 6）

- 目标：`Teeeio/advanced_compiler_agent`（`team` 分支）`operators/GQAVarlenFwdOp/submission/`；
  新仓规则 **MBU ≥ 80**（`check.py --describe` / `catalog.json`）。旧 12-17 的 33 例 MFU 14.752%、
  MBU 8.438%（read-flush / 5 repeats / 1575.4 GB/s）仅作历史参考，不能与当前口径直接比较。
- **本版状态（第五轮/r4，2026-12-29，卡 6）**：online 共享 running max 的根因（N-lane store 的
  mask/extent）+ group=8 sink 启用；33 measured / 6 failed（gemma4 D=512）/ 39 rows，33 例均值
  **MBU 14.3017%（B1）/ 14.1928%（B2，1 例 host 噪声离群）**（r3 14.1843%）；`source_changed=false`。
  第四轮状态记录：fp16 非 sink 改走 lcacc 冻结参考后
  **33 measured / 6 failed / 39 rows**；6 例 failed 全是 gemma4 head_dim=512 无实现；
  33 例等权均值 **MBU 12.0730%**（最高 `llama-70b-short-w256-float16` 26.4692%，最低
  `gpt-oss-q-lt-kv-float16` 7.0635%）；提交轮 `gqa-r2-card6-r2`，`source_changed=false`。
  第二轮（2026-12-27，卡 4）为 10.3791%；同窗 A 臂（`TILEOPS_GQAVARLEN_FP16L0C=0`）
  10.1977%。
- 证据：`work/submit/runs/gqa-card4-fix-r1`（33 measured/0 failed，但 `source_changed=true`：
  共享 dev 树里另一个 agent 同时改了 `mamba/causal_conv_{b64opt,small}.py`）、
  **`gqa-card4-fix-r2`（提交轮，`source_changed=false`）**；根因探针
  `tools-gqavarlen/probe_g8.py` / `probe_g8c.py` / `probe_g8d.py`（小形状，卡 4）。
  只用卡 4；protocol `development-only-unlocked`；官方 verify + 官方 `ProfilerTimer`
  （3/15/1GiB）；15 样本不删。
- candidate 13 个文件：**3 个有改动**（`gqa_varlen_v37_kt64.py`、`gqa_varlen_qrope.py`、
  `gqa_varlen_qrope_simd.py`，见 §优化原理 5），其余 10 个与开发树工作树逐字节一致；
  `candidate_sha256 = 207f16a47f89d2ff4cf18239558a288436e36d993acfa9439a3169b9eb06cbb6`
  （第三轮在 v37 上加 fp16 lcacc 门，qrope/qrope_simd 同步 `static_ref` vadd 修复）。
  共享 `kernels/ascend/__init__.py` **一字未改**。

## 优化原理

1. **packed varlen GQA 的默认链**：共享 `kernels/ascend/__init__.py` 的 GQA 门默认
   `TILEOPS_GQAVARLEN_SIDE=1`、`_QROPE=1`、`_QROPE_SIMD=1`、`_QROPE_QCACHE=1`、`_ONLINE_FIX=1`，
   装配出 7 个注册 key：`ascend`、`ascend-v16`、`ascend-v37kt`、`ascend-v37kt-sidefix`、
   `ascend-v37kt-qrope`、`ascend-v37kt-qrope-simd`、`ascend-v37kt-qrope-qcache`（后者
   `preferred_over` 覆盖其余 6 个）。路由：12 例 RoPE/FP8 非 sink → qcache，1 例 FP8+sink
   → qrope-simd，20 例非 RoPE 16-bit → sidefix；33 个可测例全部命中这 3 个 key。
2. **这组 image 想省什么**（引用共享 init 里 2026-12-20/21 的 A/B 注释，33 例 MFU 旧口径）：
   交付版 v37p **14.752%** → `SIDE=1` **17.632%** → `QROPE=1` **18.619%**
   → `QROPE_SIMD=1` **19.129%** → `QROPE_QCACHE=1` **19.272%**。sidefix 把 `forward()` 里 eager
   PyTorch 的 RoPE / FP8 dequant 挪到设备 prep kernel；qrope 把 Q 的 RoPE/FP8 变换并进 attention
   的 Q 载入；qrope-simd 用 `T.SimdVF` 代替 `T.SimtVF`；qcache 再把 prep 结果按张量 identity +
   `_version` 记忆，稳态只跑 v37_kt64 attention。v37_kt64 是 KT=64 + ones column + v_l0 double buffer；
   **bf16 无 sink / fp8 无 sink 走 lcacc**（冻结首 tile 行 max，P@V 留 L0C，每 task 一次 fixpipe
   排放），**fp16、以及任何 has_sinks 的调用走 online softmax**（逐 tile 重标定 + UB 里累加 numerator）。
3. **当前瓶颈**（旧专项 `2026-11-26-GQAVarlen-cubevector重叠受阻` + 本轮数据）：cube 与向量体已
   完全重叠，AIV/AIC cycle 比约 2（向量侧主导）；v21 想把 QK gemm 拆 stage 做 cube/vector 双缓冲，
   但 `attend_segment` 的 `T.Pipelined` trip count 含 `T.max(0, …)`（window/空请求兜底）导致 TileLang
   判成非仿射循环、多缓冲不生效，long4k 4.257 → 4.567 ms（-7%），已回滚。故 MBU 仍低：33 例均值
   10.3791%，最高 26.4491%，最低 3.3034%。
4. **目标差距是结构性的**：MBU = `declared_bytes / (latency × 1.6e12)`。以 `llama-8b-uniform-float16`
   为例，`declared_bytes=41,943,080`，80% 目标延迟 = 0.0328 ms，实测 0.211409 ms（差 6.4×）；
   `llama-70b-long-w1024-bfloat16` 目标 0.236 ms，实测 1.410282 ms；33 例实测 MFU 3.82%–43.40%，
   说明主要被向量侧/发射地板限制而非 HBM 带宽。故仍按 S3 交 active，不冒充 S4。
5. **本轮修复（online + group=8 数值回归）**：
   - **缺陷**：online 路径的「共享 running max」`max_share=8`（`_MAX_SHARE`，一个 token 的 8 行共用
     一个 running max，省每行一次标量 `vsts`）在 `group=8` 上算错**归一化分母**。小形状复现
     （H=16,H_kv=2,D=128,fp16）：token 1,2,5,6（每个 AIV 4 个 token 的中间两个）错；把 `v` 设成
     one-hot 后逐行读出权重，发现**同一行内所有 key 同比例**（真 softmax 权重 × 每行一个常数），
     反解出的分母逐行不同且不是任何别的行的 sum(exp)；`CVGQA_MAX_SHARE=1` 即精确。
     `group=4` 本来就是 `max_share=1`（所以 llama-8b 全过）；lcacc 冻结参考也用 `max_share=8` 却
     对（所以 bf16/fp8 无 sink 全过）⇒ 只在 online 分支的共享 max。
   - **门从未生效（关键坑）**：本该修它的 `TILEOPS_GQAVARLEN_ONLINE_FIX=1`（`max_share=1` + 有限
     seed `-1e30`）**在共享 init 里是空转**：`kernels/ascend/__init__.py` 顶部就
     `from tileops.kernels.ascend import (attention, …)` → `attention/__init__` → `gqa_varlen` →
     `gqa_varlen_v37_kt64`，模块在 import 时读了默认 `"0"`；该文件第 150 行的
     `os.environ.setdefault("TILEOPS_GQAVARLEN_ONLINE_FIX","1")` 已经晚了。
     实测：`import tileops.kernels.ascend` 后 `os.environ` 是 `1`，但模块 `_ONLINE_FIX is False`。
   - **修法（只在 candidate 内，默认链即生效，`=0` 仍可回退）**：`gqa_varlen_v37_kt64.py` 的
     `_ONLINE_FIX` 模块默认 `"0"→"1"`；`gqa_varlen_qrope.py` / `gqa_varlen_qrope_simd.py` 是 v37
     builder 的独立拷贝且**原来没有这个门**，补同样的门（默认 1）、`max_share=1` 与有限 seed。
     共享 init 未动。冻结参考路径（`lcacc`/`static_ref`）不受门影响。
   - **副作用与代价**：online 路径每行一次标量 `vsts`（省掉共享的收益）；只影响 group=8 的 online
     调用（此前 24 个 measured 中 online 的只有 group=4 的 5 例，`max_share` 本来就是 1，只有 seed
     从 `-inf` 变 `-1e30`，A/B 逐位相同）。**`max_share=8` 的具体错误机制仍未查明**，列入下一步。

## 实测结果

**协议**：官方 `workloads.numerics.verify`（每例 1 个输出 `o`）+ 官方
`benchmarks.ascend.timing.ProfilerTimer`（WARMUP=3、REPEATS=15、1 GiB flush、
`metric=mean_device_busy_union_ms`），卡 4，`development-only-unlocked`（site guard 只服务设备 0、
无 clock lock），15 样本全部保留、不删样本；**不 export 任何 env**（默认链）。

**两轮**（同一候选、同一命令；r1 与 r2 期间共享 dev 树发生了别的 agent 的编辑）：

| 轮次 | run-dir | measured | verify failed | `source_changed` | 等权均值 MBU |
|---|---|---:|---:|---|---:|
| r1 | `runs/gqa-card4-fix-r1` | 33 | 0 | **true**（共享树里 `mamba/causal_conv_{b64opt,small}.py` 被另一 agent 改动；最后一条 results 写完后才发生） | 10.2534%（33 例） |
| **r2（提交轮）** | `runs/gqa-card4-fix-r2` | **33** | **0** | **false** | **10.3791%（33 例）** |

r1 与 r2 的 33 个共同例：延迟差均值 **-1.31%**（r2 更快；范围 -16.0%～+0.39%，两个小窗例
`llama-8b-rope-partial-float16`(-16.0%)、`llama-8b-q-lt-kv-bfloat16`(-13.5%) 是共享机噪声——
同一候选两次跑的离散；与上版 r2 的同 24 例对比更干净：均值 -0.01%，范围 -0.33%～+0.46%）；r1 的
`source_changed=true` 只影响「源未变」的严格性，故以 r2 为提交轮（`source_changed=false`），
r1 仅作复现性证据。r2 编译次数 0（全部命中 r1 的新二进制）；r1 有 13 次 `begins to compile`
（9 个修好的 group=8 online 例 + rope/sink/fp8 的 qrope_simd 变体等，因 TIR 变化而重编）。

**9 个修复例**（上版 failed → 本版 measured；`max_abs` 0.000244–0.007813，全部在官方容差内）：

| 官方用例 | 上版 max_abs / mismatch | 本版 max_abs | 耗时 ms | MBU |
|---|---:|---:|---:|---:|
| `llama-70b-q-lt-kv-float16` | 2.658 / 96.1% | 0.000244 | 0.584511 | 4.9333% |
| `llama-70b-short-w256-float16` | 2.457 / 49.5% | 0.001953 | 0.326240 | 14.4636% |
| `llama-70b-long-w1024-float16` | 2.633 / 49.5% | 0.001953 | 3.104956 | 6.0788% |
| `gpt-oss-uniform-float16` | 2.469 / 69.2% | 0.001953 | 0.269962 | 8.7394% |
| `gpt-oss-q-lt-kv-float16` | 3.645 / 96.7% | 0.000488 | 0.436456 | 3.3034% |
| `gpt-oss-rope-interleaved-float16` | 2.486 / 69.1% | 0.001953 | 0.269908 | 8.7563% |
| `qwen-ragged-rope-float16` | 2.086 / 82.3% | 0.000977 | 0.494946 | 3.7384% |
| `gpt-oss-sink-mixed-float16` | 2.135 / 94.1% | 0.000977 | 0.143778 | 9.2606% |
| `gpt-oss-sink-mixed-bfloat16` | 2.094 / 74.4% | 0.007813 | 0.143530 | 9.2766% |

**24 个上版已 measured 例（不回退）**：本版 33 例中包含全部 24 例，全部 verify 通过；
`max_abs` 与上版一致（例如 `llama-8b-uniform-float16` 0.001953、`llama-8b-q-lt-kv-float16`
0.000244、`llama-70b-q-lt-kv-bfloat16` 0.001953、`llama-8b-fp8-*` 0.00390625 均与上版同值）。
耗时对比（本版 r2 vs 上版 r2，同一协议、同机、不同 window）：

| 对照例（不受影响的路径） | 上版 ms | 本版 ms | 差 |
|---|---:|---:|---:|
| `llama-8b-uniform-float16`（group=4 online） | 0.210824 | 0.211409 | +0.28% |
| `llama-8b-q-lt-kv-float16`（group=4 online） | 0.317859 | 0.316849 | -0.32% |
| `llama-8b-short-w256-float16`（group=4 online） | 0.199672 | 0.200273 | +0.30% |
| `llama-70b-q-lt-kv-bfloat16`（group=8 lcacc） | 0.264412 | 0.264212 | -0.08% |
| `gpt-oss-uniform-bfloat16`（group=8 lcacc） | 0.158406 | 0.158409 | +0.00% |
| `llama-70b-short-w256-bfloat16`（group=8 lcacc） | 0.178879 | 0.178403 | -0.27% |

同门 A/B（`TILEOPS_GQAVARLEN_ONLINE_FIX=0` vs 不设=1）在 group=4 online 4 例 + bf16 lcacc 2 例 上
输出**逐位相同**（`tools-gqavarlen/probe_ab_group4.py` 的 `.npy` dump 比较），见
`work/submit/ab-group4/`。所以本次改动对已 measured 的路径是**数值不变的**，上面的毫秒差是噪声。
（注：9 个修复例没有「上版计时基线」——上版 verify 失败不产生计时；本版是它们的首次计时。）

**FP8 5 例（harness 限制，非 kernel）**：`llama-8b-fp8-…` 10.6589%、`llama-8b-fp8-sink-…`
7.3637%、`llama-8b-fp8-w256-…` 11.3997%、`llama-70b-fp8-q-lt-kv-…` 7.4380%、`qwen3-fp8-ragged-…`
8.8985%，`max_abs_err=0.00390625`。官方 `_unchanged` 用 `torch.testing.assert_close` →
`aclnnIsClose` 不支持 `DT_FLOAT8_E4M3FN`（error 161002）；`tools-gqavarlen/measure_operator.py`
加 driver-only 的 `_fp8_safe_unchanged`（uint8 位视图 `torch.equal`，rtol=0/atol=0），dev 树未改。
正式 runner 在同一 venv 上跑这 5 例仍会先撞该错误，需公共 PR 给 `workloads/numerics._unchanged`
补 float8 分支。

**6 例无实现**：`gemma4-26b-a4b-ragged-{bfloat16,float16}`、`gemma4-31b-q-lt-kv-{bfloat16,float16}`、
`gemma4-31b-uniform-{bfloat16,float16}` 的 head_dim=512 被所有 7 个 key 的 `refusal()` 拒绝
（`requires head dim 64 or 128, got 512`），写 `failed`、无计时。

## 更正：上一版「ONLINE_FIX=0 逐位相同 ⇒ 与门无关」是无效结论

上一版记录：「`TILEOPS_GQAVARLEN_ONLINE_FIX=0` 在干净 `TILELANG_CACHE_DIR` 下重新编译后，失败值
与默认门逐位相同（2.658203125 / 2.09375，96.1% / 74.4%），因此与 ONLINE_FIX 无关」。**该结论错误**：

- 探针虽然真的重编了（干净 cache、`begins to compile` 非 0），但**默认门那一侧同样读到 `"0"`**
  （见 §优化原理 5 的 import 顺序坑）——两次跑的都是 `max_share=8` 的同一份源码/二进制，
  所以「逐位相同」只说明**两次都没开门**，不说明门无效。
- 反证成立的条件是「默认门确实为 1」；本轮先证伪了这一点：`import tileops.kernels.ascend` 之后
  `os.environ[...]=="1"` 而模块 `_ONLINE_FIX is False`；再把 `TILEOPS_GQAVARLEN_ONLINE_FIX=1`
  **在 python 启动前 export**，group=8 小形状与 9 个官方例立刻全对（`max_share=1` 也对）。
- 教训两条：(a) env 门 A/B 必须确认「模块实际读到的值」，而不仅是「环境里的值」；
  (b) `setdefault` 型默认门必须早于相关模块 import，否则模块内默认值才是真正生效的那个。

## 局限与回退

1. **`max_share=8` 的 online 共享 max 机制未查明**：本轮用既有 `_ONLINE_FIX` 门修（`max_share=1`），
   不是根因级修复；对 group=8 online 有每行一次标量 `vsts` 的代价（上版 9 例无计时基线，无法量化）。
   group=16 的同类失败（代码注释里记的 group=16/dim=128）仍然存在。
2. **共享 init 的门序问题仍在**：`TILEOPS_GQAVARLEN_SIDE/QROPE/QROPE_SIMD/QROPE_QCACHE` 的
   `setdefault` 也在 import 之后；它们只控 import 开关（intended 生效点在 import 之后），暂时无害，
   但「声明默认 ≠ 生效默认」的隐患需公共 PR 修。
3. **FP8 harness 限制**：driver 桩只解决测量；正式 runner 仍需公共 PR 给 `_unchanged` 补 float8 分支。
4. **6 例 gemma D=512 无实现**。
5. **S3 不是 S4**：33 例均值 MBU 10.3791%，距 80% 差 69.6 个百分点；且 6 例无实现。
6. **共享树并发编辑**：本轮 r1 `source_changed=true`（另一个 agent 同时改 mamba 文件）；提交用 r2
   （`false`）。共享机器的任何跑数都要检查 `result.json.source_changed`。
7. **缓存坑（沿用上版记录）**：TileLang 缓存按 TIR 命中；改代码后必须确认 `begins to compile`
   计数 > 0（本轮 r1 13 次、r2 0 次）。env 门 A/B 若 TIR 不变，换 cache 目录也没用——要先确认
   模块实际读到的门值。
8. **回退开关**：`TILEOPS_GQAVARLEN_ONLINE_FIX=0` 回到 `max_share=8`（group=8 online 会重新错）；
   共享 init 的 `TILEOPS_GQAVARLEN_SIDE/QROPE/QROPE_SIMD/QROPE_QCACHE=0` 回退到 `ascend-v37kt`；
   `CVGQA_VARLEN_IMPL=v35p` 退回 v35。
9. **可比性**：旧 33 例 MBU 8.438% 与本版 33 例 10.3791% 的 case 集、flush、峰值都不同，不能直接比。

## 下一步

1. **查明 `max_share=8` 的 online 共享 max 错在哪**（候选：共享 `alpha`/`maximum` 的多 lane 存储、
   `block_sum` 与 P 的尺度不一致、group 内行序；小形状 already 能 1 秒复现，可二分），查明后恢复共享
   以省掉标量 `vsts`，并顺带解 group=16。
2. **公共 PR 同步**：`kernels/ascend/__init__.py` 的 5 个 GQA 默认门 + 门序、`attention/__init__` /
   `kernels/attention/__init__` 接线、`workloads/numerics._unchanged` 的 float8 分支、本次 v37 修复
   （3 个 candidate 文件）。
3. **补 6 个 gemma4 head_dim=512 实现**（或明确 target 不支持并登记）。
4. **性能**：MBU 10.3791% → 80% 差距大；下一步仍是向量侧指令降载与解锁 cube/vector 重叠
   （去掉 trip count 里的 `T.max(0, …)` 让 `T.Pipelined` 仿射；v21 已证非仿射会失效）。
5. **判读**：`check.py --preview` 的 33/39、均值 10.3791%、6 例 no-impl、5 例 FP8 harness 均为真实记录；
   `results.jsonl` 未补零、未编造、未删样本。


## 第三轮（2026-12-28，卡 6）：fp16 冻结参考（lcacc）

- **瓶颈（分组扫描）**：33 例稳态都只剩 v37 注意力核（qcache memo 命中；rope 孪生对 0.2106 vs
  0.2114 ms、fp8 孪生 0.1722 vs 0.1717 ms）；两组系统缺口：(a) online vs lcacc ≈ 2x（16 例，
  MFU group8 D128 16.0 vs 33.9）；(b) group4 lcacc vs group8 ≈ 2x（8 例，max_share=1 +
  16 tokens/AIV 的小 DMA）。
- **改法**：`gqa_varlen_v37_kt64.py` 新增 `TILEOPS_GQAVARLEN_FP16L0C`（模块默认 1，`=0` 回退
  online）。`lcacc` 判据扩为 `dtype=="bfloat16" or fp16_lcacc`，fp16 走 KT=64 + ones + VL0DB +
  M=128；首 tile 参考改为**掩码后** group max（vsel 只在 `first` 分支、只在 fp16_lcacc 时 trace）
  加 `CVGQA_FP16_MARGIN=3`（bf16 仍 40）；P@V 在 L0C 跨 tile 累加，每行去掉 alpha/max 标量
  vsts + vcadd/block_sum + vsel。bf16 与 has_sinks 的 TIR 不变。
  `qrope`/`qrope_simd` 同步修 `static_ref` 路径 `accumulated` 漏赋值（默认关，TIR 不变）。
- **正确性**：33/33 measured、0 failed、提交轮 `source_changed=false`；9 个上轮修复的
  group=8 例中 7 例 fp16 非 sink 改走 fp16 lcacc 后全部 verify 通过（max_abs 0.000244~0.001953），
  2 例 sink 仍走 online max_share=1；group=4 的 8 例全部通过；6 例 gemma4 仍 failed（无实现）。
- **性能（默认链，3/15/1GiB）**：13 个 fp16 非 sink 例 −18%~−55%（`llama-70b-q-lt-kv-float16`
  0.5845→0.2678、`llama-70b-long-w1024-float16` 3.1050→1.4034、`qwen-ragged-rope-float16`
  0.4949→0.2300、`gpt-oss-uniform-float16` 0.2700→0.1583、`llama-8b-uniform-float16`
  0.2114→0.1726）；bf16 例不变。33 例均值 MBU 10.3791%→12.0730%（+1.69pp），MFU
  18.16%→21.48%。
- **负结果**：`CVGQA_TWOPASS=1`（两趟精确 max）D128 +7~9%、D64 −9%，弃；
  `V16_TOKEN_MULT=8`（online M=128）正确但 2x 慢，弃。fp16 lcacc margin=6 时
  `llama-70b-short-w256-float16` 4 个元素超 atol（P 缩到 e^-6 后尾部 fp16 subnormal），margin=3
  通过。
- **数据**：A `gqa-r2-A-gate0` 10.1977%（source_changed=true，共享主机另一 agent 在跑期间编辑）、
  r1 `gqa-r2-card6-r1` 11.9856%（3 个 >1.5×中位离群样本）、r2 `gqa-r2-card6-r2` 12.0730%
  （1 例 2 个 >2×离群样本；15 样本不删）；探针 `gqa-r2-probe-*`（twopass/vadd、fp16l0c、
  margin2/3、m128）。
- **下一步**：group=4 lcacc 跨 token max_share（base 8 对齐）预估 8 例 +5~8%；online group=8
  共享 max 根因；M=256/更大 M 的 L0A/L0B 预算；公共 PR 同步共享门序、FP8 `_unchanged`、
  v37 的 ONLINE_FIX 与 fp16 lcacc 门。


## 第四轮（2026-12-29，卡 6）：group4 lcacc 跨 token max_share（r3）

- **瓶颈**：group=4 的 lcacc 行块 64 行/AIV，`rows_per_token=4 != _MAX_SHARE(8)` 使
  `max_share=1` → 每 tile 64 次 `vld(maximum[..], BRC_B32)`（group8 只 8 次）+ first tile 64 次
  标量 store；16-bit 的 6 个 llama-8b 家族 × fp16/bf16（12 例）+ 2 个 fp8 非 sink 走这条路径。
- **改法**（只改 `gqa_varlen_v37_kt64.py`；`CVGQA_G4_SHARE` 模块默认 8，`=0` 回退 r2）：
  `lcacc and key_tile==64 and rows_per_token==4 and vector_rows%8==0` 时 `max_share=8`。
  `share_blocks` 重排：一个块 = 8 行 = 2 个 token；先按 token 各算一次 mask，再按 8 行 max 组循环，
  每行用 `row // rows_per_token - block_tokens[0]` 取自己的 mask（`vsel`/`vexpdif` 都是每行 mask）；
  `maximum[base]` 的 first-tile store 由 8 次标量 ONEPT 变 1 次 8-lane `NORM_B32`（32B 对齐）。
  bf16 仍是不掩码首 tile group max + margin 40；fp16 仍是掩码后首 tile group max + margin 3。
- **正确性**：默认门 33/33 measured、0 failed、`source_changed=false`（B1/B2 均从冻结快照
  `gqa-r3-snap`）；group4 15 例（含 fp8-sink）与 r2 的 9 个 group8 修复例全过；fp16 最大
  max_abs 0.001953、bf16 0.015625；6 例 gemma4 仍 failed。数值边界：fp16 参考跨 2 token，
  score 跨 token 差 > ~13.6 时低分 token 的 P 会下溢（本轮 33 例未触发）；与 r2 的 tile-0
  参考/margin 同属启发式；`CVGQA_G4_SHARE=4`（per-token 4 行，未测）或 `=0` 可回退。
- **性能**：6 例探针 −23%~−38.5%；B2 默认门 33 例均值 **MBU 14.1843% / MFU 24.896%**
  （B1 13.9164% / 24.1501%；r2 12.0730% / 21.48%）；group4 15 例 mean latency 降约
  25–38%（如 `llama-8b-uniform-float16` 0.1726→0.1293、`llama-8b-long-w1024-float16`
  1.3353→0.8398、`llama-8b-q-lt-kv-float16` 0.2576→0.1582）。最高 26.5439%
  （`llama-70b-short-w256-float16`），最低 6.964%（`gpt-oss-q-lt-kv-float16`）。
- **A/B/A**：A1（gate=0，全 33，`source_changed=false`，23:10–23:22 有宿主切时外扰）均值
  11.4943%（median 口径 11.9519%），其 group4 16-bit 例 median 与 r2 一致（±0.9%）；
  A2（gate=0，group4-only 15 例，B2 之后同窗）均值 11.6896%
  （median 口径 11.696%），group4 B2/A2 median ratio 与 r2→B2 一致。
- **负结果 / 上游需求**：Q/O 小 DMA 合并放弃（`T.copy` GM→L1 只有 2D MTE 描述符，3D region
  ICHECK「Outer-loop lowering is not yet implemented」）；online group8 共享 max 根因仍未查明
  （3 个 sink 例继续 max_share=1）；group=16 同类未动；`CVGQA_G4_SHARE=4` 未测。
- **下一步**：group8 online 共享 max 根因（可让 3 个 sink 例也用 8 行）；group=16 同类；Q/O
  DMA 需 TileLang 3D/outer-loop copy 或改 Q 紧凑布局；gemma4 D=512；公共 PR 同步门序与 fp8 桩。

## 第五轮（2026-12-29，卡 6）：online 共享 max 根因（N-lane store 的 mask/extent）+ group=8 sink 启用（r4）

- **根因（定论）**：r2 起 online 路径 `max_share=8` 在 group=8 上算错。`T.simd.vsts(addr, src, mask,
  dist, extent)` 里 `extent` 只决定 `access_ptr` 的 footprint，**限制 store 宽度的是 mask**；
  shared-max 的 N 行 store 传的是 `mask=full` + `extent=8`，`get_kernel_source()` 生成
  `simd_inst::vsts_norm(row_max, ptr, 0, full)` → 每个 8 行组写 64 lanes：
  1) `maximum`（UB `[41216,41280)`）从 base 8/16/24 越界进紧邻的 `denominator`（`[41280,41344)`），
     把 `denominator[0..23]` 覆盖成上一组的 `row_max`；
  2) 同一 VF 内组的 store 先于下一组读 `previous_max`，故第 1/2/3 组的 `previous_max` 是上一组 max
     （不是种子 -inf）→ `factor = exp(prev - row_max)` 非 0；
  3) 分母更新 `total = total*alpha + block_sum` 给每个 AIV 第 1、2 个 token（中间两个 8 行组）多出
     `stale_row_max × factor` → 每行一个不同常数；单 tile tiny probe（T=8、key_tile=128，alpha 本应
     乘 0）即复现。v=ones 时 `O = sum_j P_j / denom` 修复前中间两组为 0.02~0.6（≠1），反解
     `denom = block_sum + row_max3*factor` 与数据吻合。
- **排除的旧假设**：24-slot VF 栈溢出（同 VF 的 lcacc 8 行组从未错）、跨 tile denominator 合并
  （单 tile 已错）。lcacc 不用 alpha、`first` 分支不读 `previous_max`、ones-column 在 task 末覆盖
  denominator ⇒ r3 的 group4 跨 token 共享一直正确。
- **改法**（`gqa_varlen_v37_kt64.py`）：online 分支的 `alpha`/`maximum` N 行 store 用
  `update_mask(len(max_rows), 32)` 作 mask（`extent` 保留）；lcacc 分支保持 r3 的 store（TIR 与 r3
  逐字节相同，31 例 lcacc 缓存命中）。新门 `CVGQA_ONLINE_SHARE`（模块默认 1；`=0` 回退 r3）：
  non-lcacc/non-static_ref 且 `rows_per_token == _MAX_SHARE` 时 `max_share=8`；有限 seed 在
  `_ONLINE_FIX or _ONLINE_SHARE` 时保持。只覆盖 group=8 online 例（2 个 gpt-oss-sink）；
  `llama-8b-fp8-sink`（group=4 online，qrope-simd）仍 `max_share=1`。
- **正确性**：A/B/A 3 例 verify 3/3（max_abs f16 0.00195 / bf16 0.015625 / fp8 0.003906）；
  官方两轮 33/33 measured、0 failed、`source_changed=false`（B1/B2/B3 均从冻结快照 `gqa-r4-snap`）。
  6 例 gemma4 D=512 仍 failed。
- **性能**（3/15/1GiB，卡 6）：A/B/A median（A1/B/A2）`gpt-oss-sink-mixed-float16`
  0.1442/0.1123/0.1443 ms、`-bfloat16` 0.1455/0.1120/0.1465 ms（**−22.1% / −22.9%**）；
  `llama-8b-fp8-sink` 不变（0.2495/0.2487/0.2499）。B1 33 例均值 **MBU 14.3017%**（o15 1/o2 0）、
  B2 **14.1928%**（o15 2/o2 1，`llama-70b-short-w256-bfloat16` 2 个 >1.5×、1 个 >2× host 噪声），
  r3 14.1843%；MFU 24.87/24.84 vs r3 24.90。两个 sink 例 MBU 9.25/9.33 → 11.9/12.1。
- **gemma4 D=512（本轮不做，能力缺口）**：不是 D 配置——`q_l0` 128KB > L0A 64KB、`k_l0+v_l0`
  128KB > L0B 64KB、`value_l0c` 256KB、UB keys/values 各 64KB×2 + `value_tile` 128KB + `result` 64KB，
  且 lcacc 无按 dim 分块的累加路径；需新 kernel body（QK 分块 + PV 按 128 维分块），估 2–3h，
  且 MBU 预计 3–7%，会把均值拉到 ~12.3–13.0。
- **未做**：`softmax_simd`/qrope 的 group=4 online 跨 token 共享（`llama-8b-fp8-sink`）；lcacc 分支同源的
  64-lane store 清理（几何上无害、需重验 33 例）；group=16；leader 建议的 llama-70b-long-w1024 /
  short-w256 / uniform 公共开销（本轮时间用尽，未做）。



## 第六轮（2026-12-30，卡 5）：gemma4 D=512 覆盖（33/39→39/39）+ D=128 的 KT=128 拆两个 64-key QK gemm（r6）

- **背景**：r4 后 33 measured / 6 failed（gemma4 D=512 全部是 refusal：7 个注册 key 的 refusal 都要求
  dim∈{64,128}）。r5 结论：低 MBU 例的瓶颈是 KV 重读放大（26–71×），M=256 撞 L0C；下一步是
  D=128 的 KT=128+ones（L0B 68KB 装不下）拆 QK。
- **D=512 新路径 `gqa_varlen_v38_d512.py`**（新文件 +1 行 import 进 v16_overlap 的 v37p 分支；
  新门 `TILEOPS_GQAVARLEN_D512` 默认 1）：6 例几何 Tq=Tkv={4096,3072,6048}、H=32/Hkv=4（group8）或
  H=16/Hkv=2、D=512、fp16/bf16、causal、无 rope/sink/window、sm_scale=None。资源账：按 v37 的
  M=128 会 q_l0=128KB>L0A、k_l0+v_l0=128KB>L0B、value_l0c=256KB，全爆 ⇒ **token_tile=2（M=16）、
  KT=64、单 L0B 缓冲 64×512=64KB 串行复用（先 K 做 QK、再 V 做 PV）**，lcacc 冻结参考（bf16 margin40 /
  fp16 margin **6**），8 行 group max store 用 `update_mask(8)`；L1 146KB、L0C 36KB、UB ~94KB。
- **D=128 split QK**（在 `gqa_varlen_v37_kt64.py` 内）：`KT=128+ones` 配合 QK 拆两个 64-key gemm
  （scores_l0c 32KB、k_l0 16KB、value_l0c 64KB → L0C 104KB、L0B 52KB），KV step 减半；修两坑：
  ① `CVGQA_G4_SHARE` 条件只在 key_tile==64 生效，split 时退回 max_share=1（group4 首版 +81%）；
  ② split 后 first tile=128 key，fp16+left-window 例的 frozen 参考从被 mask 的 half0 取 → NaN（4 例），
  改按 `win_start < first_tile*128+64` 选首个非空 half（与 KT=64 语义一致、无额外向量开销）；
  早先 ref_hi（两 half 都进参考）正确但 fp16 short-w256 +55% 慢，弃用。
  修后 A/B median（3 例）：`llama-8b-q-lt-kv-f16` 0.1597→0.1479（−7.4%）、`qwen-ragged-rope-f16`
  0.2262→0.2122（−6.2%）、`llama-70b-fp8-q-lt-kv` 0.2659→0.2507（−5.7%）；group8 两例 −5.1%/−5.4%。
- **正确性**：39/39 measured，每例官方 verify；D=512 六例 max_abs f16 ≤1.95e-3、bf16 ≤1.56e-2；
  D=128 split 路径 3 例 verify 通过；`source_changed=false`。
- **官方轮（3/15/1GiB，卡 5，快照 gqa-r7-merged-card5-snap，candidate sha c887f1d4…）**：
  r1 在 case2 出现 max/median=5.79 即中止；r2 39 例 measured 但 3 例 >2×（llama-8b-uniform-f16 2.83、
  -bf16 15.27、llama-8b-q-lt-kv-f16 2.97），均值 12.4024%；**r3 干净（无 >2×）**
  **均值 MBU 12.7744%**（33 例子集 14.3697%、6 gemma 4.0002%、MFU 24.1294%）；历史 33 例 r4 为
  14.1928%。r1/r2 保留、未删除，均未采用。
- **局限**：gemma D=512 例 MBU 只有 3.9–4.3%（单 L0B 串行、小 M、无流水），拉低 39 例均值约 1.4pp；
  r2/r3 的差异是宿主噪声（当时 load ~50–65，仍有别人 agent 占用卡 4/6 的短任务）。
- **下一步**：D=512 例需更宽 L0B/L0C 利用与 K/V 重叠；D=128 split 已有效可继续推；
  OpenTileIR 试点（CausalConv 4/4 verify 但 0.333% MBU 布局坑；MLAKV 6/6 verify、待干净计时）已启动。
