# PagedKVCacheWriteFwdOp

[项目进度](../README.md) · [提交材料 0f08d87d](https://github.com/Teeeio/advanced_compiler_agent/tree/0f08d87dd1cb4761b8914035bf58614bb11f014e/operators/PagedKVCacheWriteFwdOp/submission) · 2026-12-31

[![PagedKVCacheWriteFwdOp · MBU 与用例覆盖](../versions/PagedKVCacheWriteFwdOp/0f08d87dd1cb4761b8914035bf58614bb11f014e.svg)](../versions/PagedKVCacheWriteFwdOp/0f08d87dd1cb4761b8914035bf58614bb11f014e.svg)

**自动摘录**　本轮　OpenTileIR 路线（连续 tile 2D DMA + extract_slice + 逐行 slot 分支… · 瓶颈　平均 MBU 48.40% 低于 90%：4 个 16-bit 小用例受启动地板限制，FP8…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 阻塞** · 负责人 wangyikang · OpenTileIR

**本轮验证**　共 7 例，正确性通过 7 例。

**平均 MBU 48.404%**，距 90% 目标还差 41.596 个百分点。

已测 7 例中，1 例的 MBU 达到 90%。最低的两例依次为 `odd-tokens-and-page-float16-float16`（0.320%）、`llama-8b-decode-bfloat16-bfloat16`（14.467%）。

**当前阻塞**　平均 MBU 48.40% 低于 90%：4 个 16-bit 小用例受启动地板限制，FP8 两例受向量转换限制；7 例中 5 例计算量为零，MFU 不可作为目标。

**下一步**　在锁频独占 950PR 上按官方 3/15 协议复测 7 例；继续评估 FP8 两例向量转换与小用例启动地板，必要时按项目方结构上限说明申请豁免。

**提交说明**　OpenTileIR 路线（连续 tile 2D DMA + extract_slice + 逐行 slot 分支 + 双半块重叠；FP8 精确除法与比较式 where clamp）。本轮按 950PR 调行块：16-bit N=256 用 R=16，qwen3 FP8 N=4096 用 R=8。7/7 验证通过（字节逐位误差0），平均 MBU 48.40%、MFU 0.045%，平均 7.0 微秒；未达 MBU 90%。

[本路线历史最佳 48.404%](https://github.com/Teeeio/advanced_compiler_agent/commit/0f08d87dd1cb4761b8914035bf58614bb11f014e)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### GPT-OSS-120B · 性能已测 1/1 · MBU 25.597%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-120b-bfloat16-bfloat16` | k 256×8×64 bfloat16 · k_pages 4096×16×8×64 bfloat16 · slot_mapping 256 int64 · v 256×8×64 bfloat16 · v_pages 4096×16×8×64 bfloat16 | 0 | opentile | 2.565 | 25.597% | -64.403 |

### Llama 8B · 性能已测 3/3 · MBU 66.615%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-decode-bfloat16-bfloat16` | k 64×8×128 bfloat16 · k_pages 4096×16×8×128 bfloat16 · slot_mapping 64 int64 · v 64×8×128 bfloat16 · v_pages 4096×16×8×128 bfloat16 | 0 | opentile | 2.267 | 14.467% | -75.533 |
| `llama-8b-decode-float16-float16` | k 64×8×128 float16 · k_pages 4096×16×8×128 float16 · slot_mapping 64 int64 · v 64×8×128 float16 · v_pages 4096×16×8×128 float16 | 0 | opentile | 2.130 | 15.397% | -74.603 |
| `llama-8b-prefill-bfloat16-bfloat16` | k 8192×8×128 bfloat16 · k_pages 4096×16×8×128 bfloat16 · slot_mapping 8192 int64 · v 8192×8×128 bfloat16 · v_pages 4096×16×8×128 bfloat16 | 0 | opentile | 24.699 | 169.983% | +79.983 |

### 通用场景 · 性能已测 1/1 · MBU 0.320%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `odd-tokens-and-page-float16-float16` | k 7×2×64 float16 · k_pages 5×7×2×64 float16 · slot_mapping 7 int64 · v 7×2×64 float16 · v_pages 5×7×2×64 float16 | 0 | opentile | 1.410 | 0.320% | -89.680 |

### Qwen3-235B · 性能已测 2/2 · MBU 56.532%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-fp8-bfloat16-float8_e4m3fn` | k 4096×4×128 bfloat16 · k_pages 4096×16×4×128 float8_e4m3fn · k_scale 1 float32 · slot_mapping 4096 int64 · v 4096×4×128 bfloat16 · v_pages 4096×16×4×128 float8_e4m3fn · v_scale 1 float32 | 0 | opentile | 10.768 | 73.225% | -16.775 |
| `qwen3-235b-fp8-fp16-float16-float8_e4m3fn` | k 1024×4×128 float16 · k_pages 512×32×4×128 float8_e4m3fn · k_scale 1 float32 · slot_mapping 1024 int64 · v 1024×4×128 float16 · v_pages 512×32×4×128 float8_e4m3fn · v_scale 1 float32 | 0 | opentile | 4.948 | 39.840% | -50.160 |

## 提交者的分析与经验

### PagedKVCacheWriteFwdOp · OpenTileIR 经验

### 优化原理

算子为访存/散写型：prefill 主例 `llama-8b-prefill-bfloat16-bfloat16` 搬 67.17 MB，瓶颈在 HBM 1:1 读写带宽；decode/gpt-oss/odd 仅 0.01–1 MB，瓶颈是 kernel 启动与描述符开销；FP8 主例 `qwen3-235b-fp8-bfloat16-float8_e4m3fn` 额外受 SIMD 向量转换限制（profile 中 `aiv_vec_time` 约占 60–75%）。实现把 1 个 program 的 R 个连续 token 拆成两个 R/2 半块（`_kv_write_split`），每半块每池一次 2D 连续 tile DMA 读入，用 `extract_slice` 零开销取行，在逐行 `slot >= 0` 分支中 1-D DMA 写回；半块 A 的写回与半块 B 的加载/转换部分重叠。FP8 数值路径用精确 fp32 除法、比较式 `where(y>448,448,y)`/`where(y<-448,-448,y)`（NaN 比较均假从而原样保留、±inf/溢出饱和到 ±448）和后端 `ftof fp8e4nv`。去掉旧的“向量 slot 加载 + `tl.min` + 统一分支双份代码”后 IR 由 566–592 行降到 543 行且每 tile 仅 1 次 VF 调用，prefill 26.97→25.84 µs、qwen3-fp8 15.75→12.72 µs；再叠加双半块与 where clamp 得到最终值。

### 实测结果

官方 7 例 Verify 全部通过（`max_abs_err = 0.0`，每例 2/2 输出、输入保持检查通过；FP8 参考/比较按 torch_npu 限制用 uint8 字节视图等价处理）。开发实测（1 GiB 刷洗、预热 3 次、采样 15 次、`mean_device_busy_union_ms`，未锁频，`development-only-unlocked`）7 例等权平均 MBU 48.40%，MFU 平均 0.045%，平均耗时 6.97 µs。逐例：`llama-8b-decode-bfloat16-bfloat16` 2.27 µs（MBU 14.47%）、`llama-8b-decode-float16-float16` 2.13 µs、`llama-8b-prefill-bfloat16-bfloat16` 24.70 µs（MBU 169.98%）、`qwen3-235b-fp8-bfloat16-float8_e4m3fn` 10.77 µs（MBU 73.22%，MFU 0.213%）、`gpt-oss-120b-bfloat16-bfloat16` 2.57 µs（25.60%）、`odd-tokens-and-page-float16-float16` 1.41 µs、`qwen3-235b-fp8-fp16-float16-float8_e4m3fn` 4.95 µs（MBU 39.84%）。本轮 R 调优：gpt-oss N=256 16-bit R 8→16（2.77→2.57µs），qwen3 FP8 N=4096 R 16→8（11.77→10.77µs）；平均 MBU 46.97%→48.40%。对照本仓 `operators/PagedKVCacheWriteFwdOp/perf/perf.json` 的历史 perf_opt 记录（不同日期、单次报告，仅作定位）：prefill 32.304 µs、qwen3-fp8 14.506 µs、fp8-fp16 5.376 µs、decode 2.381/2.509 µs、gpt-oss 2.749 µs、odd 2.063 µs，本次 7 例均持平或更快；未做同卡锁频 A/B。 同一 950PR 开发环境、同协议的旧路线 AscendNPU-IR 候选（另会话官方 runner dev-unlocked 7 例 7/7 measured）约 48.5–49.3% MBU（prefill 173.10%、qwen3-fp8 71.60%、fp8-fp16 40.93%、decode 2.13/2.10 µs、gpt-oss 2.63 µs、odd 1.47 µs），比本 OpenTileIR 候选高约 1.6–2.3 个百分点；因旧路线仍未达 70% 线，按团队切换规则本轮提交 OpenTileIR 路线，旧路线成果仅保留本地备份作对照。

### 局限与回退

平均 MBU 46.97% 未达 90% 目标：prefill 单例已 166.91%，但 decode/gpt-oss/odd 受微秒级启动地板限制（空 kernel 实测约 0.42+0.015·blocks µs），FP8 两例仍受 OpenTileAS SIMD VF 转换吞吐限制。失败或回退的尝试：`multibuffer=True` 在多 buffer 组时插入 `PIPE_ALL` barrier（row R=8 662 vs 28 µs）；`insert_slice` 回填逐块触发整 tensor 拷贝（747 µs）；按 64 元素 `extract_slice` 分块转换触发 `npu.cvt` 对 `vector<64xf32>` 不支持；2D 动态行 scatter 在 simd/mix 编译失败；scalar-uniform 统一分支、56 核波次均衡 16+1 行、split4、两阶段 dense 转换+scatter、整块加载后取半块、`tl.inline_asm_elementwise` 均更慢或不可用；标量 slot 改向量读取/拆分会增加 10–25% 耗时，已保留标量读取。`tl.clamp(propagate_nan=ALL)` 与 `min/max+cmp/vsel` 均慢于比较式 where 链。

### 下一步

最值得再测的是 FP8 两例的向量转换：若 OpenTileAS 暴露 f32→e4m3 `vcvtff` 的饱和位（RS_ENABLE）或支持从 Triton 生成 SIMT VF / 展开 SIMD VF 循环，可望去掉 4 条/64 元素的 clamp 指令或隐藏转换延迟，在 `qwen3-235b-fp8-bfloat16-float8_e4m3fn` 与 `qwen3-235b-fp8-fp16-float16-float8_e4m3fn` 上以同协议 3/15 复测并比较 MBU；同时可在空闲独占卡锁频后复测全部 7 例，确认 `llama-8b-prefill-bfloat16-bfloat16` 的带宽上限与小形状启动地板。保留标准：同一候选指纹下 7 例全部 Verify 通过且平均 MBU 提升、无单例显著回退。
