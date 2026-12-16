# CausalConv1dUpdateFwdOp

> 口径：kernel-only（ffts 原始 kernel duration 均值并集，host gap 排除）+ read-flush；
> 分母 = 当卡 `peak_cal` 现场标定（372.2 TFLOPS / HBM 1490.3 GB/s / read 1616.0 GB/s）。
> 本目录按 `advanced_compiler_agent` 的交付规范组织。

## 1. 结论

其余类，22.07 MB 的 decode 更新；DMA-only 地板 0.01417 ms = MBU 98.4%。

- **判定**：`direct`（已达标）
- **MFU** 0.20% / **MBU** 94.54%（达标线 90%）
- 一句话原因：pass 的 10.27 µs 与 DMA 完全 1:1 串行 —— 根因是生成的 asc_vf_call 把整个 UB 当参数传，与每次 load/store 冲突、预取永远被沉到调用之后。

## 2. 做了什么

- **DMA 分块扫描**（行 4→8/16、band channels 768→1344/2688）⇒ DMA-only 地板 0.0191 → 0.0139/0.0150 ms
- **「部分别名」`fuse=3`**（只把移位后的 state 别名回 `st_ub`，不别名 result）⇒ 0.0268 → **0.0250 ms**
- 被否掉的：`T.Pipelined` 只做版本不预取（生成码逐字相同）、手写 ring 把 pass 提前、物理 A/B 双缓冲、SimtVF→SimdVF（慢 39%）、`ftz_true` 快速除法（商错 31%，是低精度近似）
- **位宽翻倍**（6 次 stride-3 bf16 标量读 → 3 个 4 B 对齐 int32 字，bf16 是 fp32 高半字、reinterpret 零转换）+ `rows` 8→16（VF 调用次数减半）
- 合计：0.0310 → **0.0148 ms**，MBU **45.15% → 94.54%**

## 3. 目录

| 路径 | 内容 |
|---|---|
| `MANIFEST.yaml` | 交付清单 |
| `验收报告.md` | 三维度结语 + 证据链接 |
| `kernel/SOURCE.md` | kernel 来源与 commit |
| `perf/` | MFU/MBU 数据与优化日志 |
| `precision/` | 精度对比结果 |
| `tests/` | 正确性用例与 bench |
