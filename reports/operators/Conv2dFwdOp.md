# Conv2dFwdOp

[项目进度](../README.md) · [提交材料 a3808a31](https://github.com/Teeeio/advanced_compiler_agent/tree/a3808a31afbe1ff889724f826dea1fd9a8198728/operators/Conv2dFwdOp/submission) · 2026-12-31

[![Conv2dFwdOp · MFU 与用例覆盖](../versions/Conv2dFwdOp/a3808a31afbe1ff889724f826dea1fd9a8198728.svg)](../versions/Conv2dFwdOp/a3808a31afbe1ff889724f826dea1fd9a8198728.svg)

**自动摘录**　本轮　接手 S1 迁移/官方基线（AscendNPU-IR，TileLang） · 下一步　1) 优化 1x1（12 例，事件口径 0.3–0.7%、device-busy 5.8–12.1%）…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 fanfangfei · AscendNPU-IR · 用例版本 `conv2d-delivery-event`

**本轮验证**　共 31 例，正确性通过 31 例。

**平均 MFU 4.763%**，距 80% 目标还差 75.237 个百分点。

已测 31 例中，0 例的 MFU 达到 80%。最低的两例依次为 `mbv2-depthwise-float16`（0.006%）、`stem-float16`（0.031%）。

**下一步**　1) 优化 1x1（12 例，事件口径 0.3–0.7%、device-busy 5.8–12.1%）、3x3/5x5、depthwise/grouped/stem；2) 事件口径受约 80µs 启动间隙支配（80µs 地板下均值上限约 6.8%），需维护者确认 case_set 是否改用 device-busy（标准口径均值 14.84%）；3) 上游同步 header 修复与 GLAChunk 重复注册；4) 干净窗口复测 stage-down-5x5 离群；5) 每轮保持 31/31 verify。

**提交说明**　接手 S1 迁移/官方基线（AscendNPU-IR，TileLang）。最新规则钉 case_set=conv2d-delivery-event（legacy Event median、旧 31 例 seed、3/15/1GiB）：31/31 verify+measured，均值 MFU 4.7625%、MBU 2.0551%（目标 80，0/31 达标；Event 含约 80µs 提交间隙）。补充标准协议（device-busy union mean，干净轮）：均值 MFU 14.8394%、MBU 19.4525%。候选=新仓 kernel/convolution 24 文件；唯一代码改动 ascend_convolution.h conv_bias_mad 改用 CANN 9.2 weekly 的 10 参数 asc_mmad（bias table），修复 13 个 bias 例编译失败。24/31 例 80% 预算低于 1.5µs，均值结构性不可达。

[同路线同用例历史最佳 4.763%](https://github.com/Teeeio/advanced_compiler_agent/commit/a3808a31afbe1ff889724f826dea1fd9a8198728)

## 逐例记录

开发记录每例取样本耗时的中位数，完整版本按同一用例版本等权平均 MFU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 31/31 · MFU 4.763%

| 旧交付用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `bottleneck-expand-bias-float16` | bias 512 float16 · dilation=1 · groups=1 · input 2×128×28×28 float16 · output 2×512×28×28 float16 · padding=[0, 0] · stride=[1, 1] · weight 512×128×1×1 float16 | 0 | tileops | 81.439 | 0.669% | -79.331 |
| `bottleneck-expand-float16` | dilation=1 · groups=1 · input 2×128×28×28 float16 · output 2×512×28×28 float16 · padding=[0, 0] · stride=[1, 1] · weight 512×128×1×1 float16 | 0 | tileops | 86.011 | 0.631% | -79.369 |
| `bottleneck-reduce-bias-float16` | bias 128 float16 · dilation=1 · groups=1 · input 2×512×28×28 float16 · output 2×128×28×28 float16 · padding=[0, 0] · stride=[1, 1] · weight 128×512×1×1 float16 | 0 | tileops | 80.042 | 0.679% | -79.321 |
| `bottleneck-reduce-float16` | dilation=1 · groups=1 · input 2×512×28×28 float16 · output 2×128×28×28 float16 · padding=[0, 0] · stride=[1, 1] · weight 128×512×1×1 float16 | 0 | tileops | 85.759 | 0.633% | -79.367 |
| `classifier-1x1-bias-float16` | bias 2048 float16 · dilation=1 · groups=1 · input 1×512×7×7 float16 · output 1×2048×7×7 float16 · padding=[0, 0] · stride=[1, 1] · weight 2048×512×1×1 float16 | 0 | tileops | 78.363 | 0.347% | -79.653 |
| `classifier-1x1-float16` | dilation=1 · groups=1 · input 1×512×7×7 float16 · output 1×2048×7×7 float16 · padding=[0, 0] · stride=[1, 1] · weight 2048×512×1×1 float16 | 0 | tileops | 84.162 | 0.323% | -79.677 |
| `deeplabv3-aspp-float16` | dilation=[12, 12] · groups=1 · input 1×2048×32×32 float16 · output 1×256×32×32 float16 · padding=[12, 12] · stride=[1, 1] · weight 256×2048×3×3 float16 | 0 | tileops | 124.454 | 11.540% | -68.460 |
| `highres-bias-float16` | bias 512 float16 · dilation=1 · groups=1 · input 1×256×112×112 float16 · output 1×512×112×112 float16 · padding=[1, 1] · stride=[1, 1] · weight 512×256×3×3 float16 | 0 | tileops | 144.956 | 53.316% | -26.684 |
| `highres-float16` | dilation=1 · groups=1 · input 1×256×112×112 float16 · output 1×512×112×112 float16 · padding=[1, 1] · stride=[1, 1] · weight 512×256×3×3 float16 | 0 | tileops | 145.626 | 53.059% | -26.941 |
| `late-stage-1x1-bias-float16` | bias 1024 float16 · dilation=1 · groups=1 · input 1×256×14×14 float16 · output 1×1024×14×14 float16 · padding=[0, 0] · stride=[1, 1] · weight 1024×256×1×1 float16 | 0 | tileops | 82.613 | 0.329% | -79.671 |
| `late-stage-1x1-float16` | dilation=1 · groups=1 · input 1×256×14×14 float16 · output 1×1024×14×14 float16 · padding=[0, 0] · stride=[1, 1] · weight 1024×256×1×1 float16 | 0 | tileops | 85.668 | 0.317% | -79.683 |
| `mbv2-depthwise-float16` | dilation=1 · groups=32 · input 1×32×56×56 float16 · output 1×32×56×56 float16 · padding=[1, 1] · stride=[1, 1] · weight 32×1×3×3 float16 | 0 | tileops | 80.404 | 0.006% | -79.994 |
| `midres-bias-float16` | bias 128 float16 · dilation=1 · groups=1 · input 1×64×56×56 float16 · output 1×128×56×56 float16 · padding=[2, 2] · stride=[1, 1] · weight 128×64×5×5 float16 | 0 | tileops | 87.894 | 3.699% | -76.301 |
| `midres-float16` | dilation=1 · groups=1 · input 1×64×56×56 float16 · output 1×128×56×56 float16 · padding=[2, 2] · stride=[1, 1] · weight 128×64×5×5 float16 | 0 | tileops | 93.173 | 3.488% | -76.512 |
| `resnet-1x1-bfloat16` | dilation=1 · groups=1 · input 2×64×56×56 bfloat16 · output 2×256×56×56 bfloat16 · padding=[0, 0] · stride=[1, 1] · weight 256×64×1×1 bfloat16 | 0 | tileops | 95.498 | 0.569% | -79.431 |
| `resnet-1x1-bias-bfloat16` | bias 256 bfloat16 · dilation=1 · groups=1 · input 2×64×56×56 bfloat16 · output 2×256×56×56 bfloat16 · padding=[0, 0] · stride=[1, 1] · weight 256×64×1×1 bfloat16 | 0 | tileops | 80.352 | 0.681% | -79.319 |
| `resnet-1x1-bias-float16` | bias 256 float16 · dilation=1 · groups=1 · input 2×64×56×56 float16 · output 2×256×56×56 float16 · padding=[0, 0] · stride=[1, 1] · weight 256×64×1×1 float16 | 0 | tileops | 78.428 | 0.698% | -79.302 |
| `resnet-1x1-float16` | dilation=1 · groups=1 · input 2×64×56×56 float16 · output 2×256×56×56 float16 · padding=[0, 0] · stride=[1, 1] · weight 256×64×1×1 float16 | 0 | tileops | 86.510 | 0.628% | -79.372 |
| `resnet-3x3-bfloat16` | dilation=1 · groups=1 · input 2×64×56×56 bfloat16 · output 2×64×56×56 bfloat16 · padding=[1, 1] · stride=[1, 1] · weight 64×64×3×3 bfloat16 | 0 | tileops | 83.014 | 1.437% | -78.563 |
| `resnet-3x3-bias-bfloat16` | bias 64 bfloat16 · dilation=1 · groups=1 · input 2×64×56×56 bfloat16 · output 2×64×56×56 bfloat16 · padding=[1, 1] · stride=[1, 1] · weight 64×64×3×3 bfloat16 | 0 | tileops | 83.215 | 1.435% | -78.565 |
| `resnet-3x3-bias-float16` | bias 64 float16 · dilation=1 · groups=1 · input 2×64×56×56 float16 · output 2×64×56×56 float16 · padding=[1, 1] · stride=[1, 1] · weight 64×64×3×3 float16 | 0 | tileops | 80.631 | 1.481% | -78.519 |
| `resnet-3x3-float16` | dilation=1 · groups=1 · input 2×64×56×56 float16 · output 2×64×56×56 float16 · padding=[1, 1] · stride=[1, 1] · weight 64×64×3×3 float16 | 0 | tileops | 93.454 | 1.276% | -78.724 |
| `resnext-grouped-3x3-float16` | dilation=1 · groups=32 · input 1×128×28×28 float16 · output 1×256×28×28 float16 · padding=[1, 1] · stride=[1, 1] · weight 256×4×3×3 float16 | 0.007812 | tileops | 93.569 | 0.039% | -79.961 |
| `stage-down-3x3-bias-float16` | bias 256 float16 · dilation=1 · groups=1 · input 1×128×56×56 float16 · output 1×256×28×28 float16 · padding=[1, 1] · stride=[2, 2] · weight 256×128×3×3 float16 | 0 | tileops | 81.245 | 1.469% | -78.531 |
| `stage-down-3x3-float16` | dilation=1 · groups=1 · input 1×128×56×56 float16 · output 1×256×28×28 float16 · padding=[1, 1] · stride=[2, 2] · weight 256×128×3×3 float16 | 0 | tileops | 80.434 | 1.483% | -78.517 |
| `stage-down-5x5-bias-float16` | bias 256 float16 · dilation=1 · groups=1 · input 1×128×56×56 float16 · output 1×256×28×28 float16 · padding=[2, 2] · stride=[2, 2] · weight 256×128×5×5 float16 | 0 | tileops | 90.494 | 3.592% | -76.408 |
| `stage-down-5x5-float16` | dilation=1 · groups=1 · input 1×128×56×56 float16 · output 1×256×28×28 float16 · padding=[2, 2] · stride=[2, 2] · weight 256×128×5×5 float16 | 0 | tileops | 95.925 | 3.388% | -76.612 |
| `stem-bias-float16` | bias 64 float16 · dilation=1 · groups=1 · input 1×3×112×112 float16 · output 1×64×56×56 float16 · padding=[1, 1] · stride=[2, 2] · weight 64×3×3×3 float16 | 0 | tileops | 90.772 | 0.032% | -79.968 |
| `stem-float16` | dilation=1 · groups=1 · input 1×3×112×112 float16 · output 1×64×56×56 float16 · padding=[1, 1] · stride=[2, 2] · weight 64×3×3×3 float16 | 0 | tileops | 91.516 | 0.031% | -79.969 |
| `stride2-bfloat16` | dilation=1 · groups=1 · input 1×128×28×28 bfloat16 · output 1×128×14×14 bfloat16 · padding=[1, 1] · stride=[2, 2] · weight 128×128×3×3 bfloat16 | 0 | tileops | 80.937 | 0.180% | -79.820 |
| `stride2-bias-bfloat16` | bias 128 bfloat16 · dilation=1 · groups=1 · input 1×128×28×28 bfloat16 · output 1×128×14×14 bfloat16 · padding=[1, 1] · stride=[2, 2] · weight 128×128×3×3 bfloat16 | 0 | tileops | 79.927 | 0.182% | -79.818 |

## 提交者的分析与经验

### Conv2dFwdOp 提交记录（S3 optimization，route=AscendNPU-IR）

- 本轮是 **fanfangfei 接手后的 S1 迁移 + 官方全量基线**：第 6 版分工把 Conv2dFwdOp 分给
  fanfangfei；上游新仓没有该算子的 `submission/`（只有 `operators/Conv2dFwdOp/kernel/`
  交付快照，旧 `verdict=failed`、旧 MFU 4.83% 是 Event 计时）。
- 候选：`candidate/` 24 个非 md 文件（23 `.py` + `ascend_convolution.h`），
  `candidate_sha256 = edc4758642abd869b285601c54905e0bdcf07d00d047ff4e66bc53cdae01aea4`；
  `results_sha256 = fbc39074152f9d3be8beb03d5ff1271bc69fe691a157054ce1c5e5bdf4eef591`。
- 结果（**官方 case_set=conv2d-delivery-event**，Event 中位数；最新团队规则要求）：
  **31/31 verify + 3/15/1GiB measured**，**31 例等权 MFU 4.7625%**、MBU 2.0551%，
  目标 80，**0/31 达标**，按 **S3** 交接，不满足 S4。
- 补充标准开发协议（FFTS device-busy union mean，干净轮）：31 例等权 **MFU 14.8394%**、
  MBU 19.4525%。两个口径都记录，官方证据以 case_set 为准。

### 优化原理

Conv2dFwdOp 是 NCHW 卷积，31 个官方例全是 fp16/bf16，覆盖 1x1、3x3、5x5、
stride 2、dilation 12、groups 32、depthwise、有无 bias。实现是 TileLang Ascend
（AscendNPU-IR）编译的 Cube/Vector kernel，`perf_opt/forward.py::_AscendConv` 在构造期
按 call 形状选一条路，**权重重排、卷积和输出写回都在被计时的同一次调用内**：

| 路径 | 代表例 | 关键点 |
|---|---|---|
| `_depthwise_3x3` | `mbv2-depthwise-float16` | 每通道 3x3，vector 实现 |
| `_pointwise_contract` | classifier / late-stage / bottleneck-reduce | 1x1 直视 GEMM；3 个硬编码 tile 表项 `(512,128,784)`、`(256,1024,196)`、`(512,2048,49)`；带 bias 的通用 1x1 也走这里 |
| `_blocked_native_contract` + `_pack_3d_weights` | `deeplabv3-aspp-float16` | dilation 12 的 3x3，3D 权重打包 + img2col |
| `_native_contract`（img2col Cube） | resnet-3x3、stage-down、midres、highres、resnext-grouped | `_pack_weights` 把 W 重排到 L1 友好布局，bias 走 BT（`conv_bias_gm` → `conv_bias_bt` → `conv_bias_mad` 仅第一个 K-tile，后续 `T.gemm` 累加） |
| `_contract`（unfold-less GEMM） | 表外且无 bias 的 1x1（bottleneck-expand、resnet-1x1） | 不展开，直接 GEMM |

**本轮唯一代码改动**在 C++ 辅助 `ascend_convolution.h::conv_bias_mad`：CANN 9.2.0.weekly
（dav-3510）把 `asc_mmad` 统一成 10 参数（`m,k,n,unit_flag,disable_gemv,c_matrix_source,
c_matrix_init_val`），删掉了 release 的 9 参数 bias-offset 重载。上游仍用 9 参数，导致 13 个
带 bias 的官方用例在 C++ 编译阶段就失败。改成
`asc_mmad(acc,a,b,m,k,n,DISABLE,true,true,false)`（bias table 作 C 来源、保留 bias 值；
`offset` 在生成代码里恒为 0）。改后 13 个 bias 例全部 verify 通过（`max_abs_err=0`）。
这属于 **S1 工具链适配**，不是性能优化；本包不声称任何算法改进。

### 实测结果

### 官方口径：case_set=conv2d-delivery-event（提交包 results.jsonl）

最新 `scripts/stages` 把本算子钉在 `conv2d-delivery-event`：`metric=median_device_elapsed_ms`、
3 warmup / 15 repeats / 1 GiB flush、`case_reduce=median`、31 例用旧交付的 per-case seed、
峰值 `mfu=378.4704e12`、`mbu=1638400000000`。计时是旧交付 EventTimer 的复刻
（`torch.npu.Event` 流内 elapsed，含主机提交间隙，`reference_only`）；verify 走官方
`benchmark_case`（官方输入/参考/容差）。采用 `runs/conv2d-event1-20261231a`
（31/31 measured；1 例有 1 个 >2× 中位数样本但不影响 median；event2 有 6 例这样的样本）。
每例 1/1 输出，除 `resnext-grouped-3x3-float16`（0.0078125）外 max_abs_err 均为 0。

| case_id | dtype | µs (median) | MFU% |
|---|---|---:|---:|
| bottleneck-expand-bias-float16 | float16 | 81.4 | 0.6694 |
| bottleneck-expand-float16 | float16 | 86.0 | 0.6313 |
| bottleneck-reduce-bias-float16 | float16 | 80.0 | 0.6791 |
| bottleneck-reduce-float16 | float16 | 85.8 | 0.6332 |
| classifier-1x1-bias-float16 | float16 | 78.4 | 0.3468 |
| classifier-1x1-float16 | float16 | 84.2 | 0.3226 |
| deeplabv3-aspp-float16 | float16 | 124.5 | 11.5405 |
| highres-bias-float16 | float16 | 145.0 | 53.3163 |
| highres-float16 | float16 | 145.6 | 53.0594 |
| late-stage-1x1-bias-float16 | float16 | 82.6 | 0.3293 |
| late-stage-1x1-float16 | float16 | 85.7 | 0.3169 |
| mbv2-depthwise-float16 | float16 | 80.4 | 0.0058 |
| midres-bias-float16 | float16 | 87.9 | 3.6989 |
| midres-float16 | float16 | 93.2 | 3.4882 |
| resnet-1x1-bfloat16 | bfloat16 | 95.5 | 0.5686 |
| resnet-1x1-bias-bfloat16 | bfloat16 | 80.4 | 0.6811 |
| resnet-1x1-bias-float16 | float16 | 78.4 | 0.6978 |
| resnet-1x1-float16 | float16 | 86.5 | 0.6277 |
| resnet-3x3-bfloat16 | bfloat16 | 83.0 | 1.4370 |
| resnet-3x3-bias-bfloat16 | bfloat16 | 83.2 | 1.4348 |
| resnet-3x3-bias-float16 | float16 | 80.6 | 1.4808 |
| resnet-3x3-float16 | float16 | 93.5 | 1.2765 |
| resnext-grouped-3x3-float16 | float16 | 93.6 | 0.0389 |
| stage-down-3x3-bias-float16 | float16 | 81.2 | 1.4689 |
| stage-down-3x3-float16 | float16 | 80.4 | 1.4831 |
| stage-down-5x5-bias-float16 | float16 | 90.5 | 3.5920 |
| stage-down-5x5-float16 | float16 | 95.9 | 3.3881 |
| stem-bias-float16 | float16 | 90.8 | 0.0318 |
| stem-float16 | float16 | 91.5 | 0.0309 |
| stride2-bfloat16 | bfloat16 | 80.9 | 0.1798 |
| stride2-bias-bfloat16 | bfloat16 | 79.9 | 0.1822 |
| **31 例等权均值** | | | **4.7625** |

### 补充：标准开发协议（FFTS device-busy union mean）

`benchmarks.ascend.runner.benchmark_case` + `ProfilerTimer`，3 warmup / 15 repeats /
1 GiB flush、`mean_device_busy_union_ms`、卡 4、`development-only-unlocked`。采用
`runs/conv2d-full3-20261231a`（passed=31 / failed=0 / source_changed=false；干净轮：
31 例 15 样本中无一样本超过本例中位数 2 倍，最大 max/median=1.14）。每例 1/1 输出。

| case_id | dtype | µs | MFU% |
|---|---|---:|---:|
| bottleneck-expand-bias-float16 | float16 | 5.745 | 9.4889 |
| bottleneck-expand-float16 | float16 | 5.630 | 9.6453 |
| bottleneck-reduce-bias-float16 | float16 | 5.119 | 10.6181 |
| bottleneck-reduce-float16 | float16 | 4.902 | 11.0773 |
| classifier-1x1-bias-float16 | float16 | 4.004 | 6.7876 |
| classifier-1x1-float16 | float16 | 3.716 | 7.3067 |
| deeplabv3-aspp-float16 | float16 | 79.553 | 18.0541 |
| highres-bias-float16 | float16 | 99.038 | 78.0359 |
| highres-float16 | float16 | 98.609 | 78.3580 |
| late-stage-1x1-bias-float16 | float16 | 4.698 | 5.7904 |
| late-stage-1x1-float16 | float16 | 4.412 | 6.1545 |
| mbv2-depthwise-float16 | float16 | 6.894 | 0.0676 |
| midres-bias-float16 | float16 | 15.051 | 21.6000 |
| midres-float16 | float16 | 15.018 | 21.6410 |
| resnet-1x1-bfloat16 | bfloat16 | 4.624 | 11.7446 |
| resnet-1x1-bias-bfloat16 | bfloat16 | 4.843 | 11.3004 |
| resnet-1x1-bias-float16 | float16 | 4.842 | 11.3025 |
| resnet-1x1-float16 | float16 | 4.504 | 12.0556 |
| resnet-3x3-bfloat16 | bfloat16 | 7.056 | 16.9065 |
| resnet-3x3-bias-bfloat16 | bfloat16 | 7.160 | 16.6756 |
| resnet-3x3-bias-float16 | float16 | 7.239 | 16.4928 |
| resnet-3x3-float16 | float16 | 7.221 | 16.5202 |
| resnext-grouped-3x3-float16 | float16 | 8.609 | 0.4227 |
| stage-down-3x3-bias-float16 | float16 | 9.010 | 13.2461 |
| stage-down-3x3-float16 | float16 | 9.010 | 13.2393 |
| stage-down-5x5-bias-float16 | float16 | 22.591 | 14.3891 |
| stage-down-5x5-float16 | float16 | 22.447 | 14.4789 |
| stem-bias-float16 | float16 | 6.486 | 0.4444 |
| stem-float16 | float16 | 5.189 | 0.5453 |
| stride2-bfloat16 | bfloat16 | 5.300 | 2.7459 |
| stride2-bias-bfloat16 | bfloat16 | 5.043 | 2.8871 |
| **31 例等权均值** | | | **14.8394** |

- 轮次：标准口径 `full1` 18/31（13 个 bias 例因 9 参数 `asc_mmad` 编译失败）→ 修 header 后
  `full2` 31/31 但 1 个离群样本（`resnet-3x3-bias-bfloat16` 15 样中 1 个 19.21µs，
  max/median=2.64，raw 均值 14.4291%）→ `full3` 31/31 干净轮，采用（14.8394%）。
- 事件口径：`event1` 均值 4.7625%（1 例 1 个 >2× 样本，median 不受影响）→ `event2`
  均值 4.7931%（6 例含 >2× 样本）→ 采用事件较少的 `event1`，保留全部样本。

### 局限与回退

- **两个口径都远未达到 80%**：官方事件口径 4.7625%，标准 device-busy 口径 14.8394%。
- **事件口径的 80µs 地板**：最小延迟 78.4µs 是主机提交间隙/启动开销；按 80µs 地板估算，
  31 例均值上限约 **6.79%**，本提交 4.7625% 已达上限的 70%。`conv2d-delivery-event` 是
  legacy Event 计时（`reference_only`、含 launch gaps），与 FFTS device-busy 不可直接比较；
  这是官方 S3 记分口径，需维护者确认是否应改用标准 device-busy。
- **标准口径的地板**：24/31 例的 80% 预算 `flops/(0.8×378.4704 TFLOPS)` 低于 1.5µs（最小
  0.006µs），实测最小 3.716µs；按 1.5 / 2 / 3 / 4µs 理想地板，31 例均值上限约
  46.0% / 39.0% / 32.0% / 28.5%。80% 均值在现有形状集合上结构性不可达，需维护者确认
  豁免/口径；因此本包按 **S3** 交接，不满足 S4。
- 小形状（device-busy）：`classifier-1x1` 3.72µs、`late-stage-1x1` 4.41µs、
  `resnet-1x1` 4.50µs、`bottleneck` 4.90–5.75µs、`stem` 5.19µs、`stride2` 5.04–5.30µs。
- `mbv2-depthwise`（0.07%）与 `resnext-grouped`（0.42%）总 FLOP 只有 1.76M / 13.77M，
  80% 预算 0.006µs / 0.046µs，同样受地板支配。
- `resnext-grouped-3x3-float16` 的 `max_abs_err=0.0078125` 是 31 例唯一非 0，仍通过官方容差。
- 开发 harness 与工具的偏离（均已披露）：
  1. 9dfa451 的 `GLAChunkFwdOp` 重复注册会让 `tileops.ascend` 整个 backend 被跳过；本轮用
     `tools-conv2d/sitecustomize.py` 容忍重复注册（保留先注册者），与 Conv2d 无关。
  2. harness 用私有副本 `tools-conv2d/harness-9dfa451`（与上游仅差本 header 修复）。
  3. 卡 4 不使用站点 guard（仅支持卡 0），未锁频，协议标签 `development-only-unlocked`。
- 回退：header 的 9 参数写法只能在 CANN 9.2.0 release 编译器下编译；weekly 下 13 个 bias 例
  失败（18/31 verify）。若要回退，需要把工具链切回 release 编译器。

### 下一步

1. **口径确认（最优先）**：`conv2d-delivery-event` 的 Event 计时含约 80µs 主机提交间隙，
   80µs 地板下均值上限 6.8%；请维护者确认是否改用标准 FFTS device-busy
   （本轮已给 14.8394%，且无 `>2×` 中位数样本）。
2. **1x1 路由**（12 例，device-busy 5.8–12.1%）：表外无 bias 的 `bottleneck-expand`、
   `resnet-1x1` 走 `_contract`，带 bias 的走通用 `_pointwise_contract`；先做 tile（bm/bn/bk）
   与权重重排的 A/B，用标准口径同窗判定。
3. **3x3/5x5 路由**（resnet-3x3 16.5–16.9%、stage-down 13.2–14.5%、midres 21.6%、
   deeplabv3-aspp 18.1%）：对比 `_native_contract` 与 `_blocked_native_contract` 的
   pack/尾块；highres 已 78.0–78.4%，先看能否到 80%。
4. **特殊路由**：stem（3→64、stride2）、stride2、grouped 32、depthwise 32 — 受地板支配，
   若要改善需为极小 shape 换更轻的 kernel 或跳过打包。
5. 与维护者确认 31 例平均 80% 的可行性/豁免；后续每轮保持 31/31 verify，两个口径都记录
   （标准口径按干净轮规则），本包作为 A/B 对照。
