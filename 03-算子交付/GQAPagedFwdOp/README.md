# GQAPagedFwdOp

> 口径：kernel-only（ffts 原始 kernel duration 均值并集，host gap 排除）+ read-flush；
> 分母 = 当卡 `peak_cal` 现场标定（372.1 TFLOPS / HBM 1486.0 GB/s / read 1609.9 GB/s）。
> 本目录按 `advanced_compiler_agent` 的交付规范组织。

## 1. 结论

CV 类，fp16、`max_share=1`；代表用例 `llama-8b-float16-float16`（heads=32、KV heads=8、group=4、dim=128、cache_lens=4096、M=128、key_tile=128）。稳态向量侧 16.55 条/行（12 条算术地板 + 4.5 条簿记）。

- **判定**：`failed`
- **MFU** 49.45% / **MBU** 9.01%（达标线 80%）
- 一句话原因：MFU 49.45% 距 80% 仍差 1.62 倍：aiv/aic=2.28 说明向量侧已成主墙，而 M=256 需 128 KiB L0A（L0A 仅 64 KiB，实测设备 trap）、L0C 累加器跨 stage 被编译器禁止、KT=64 的收益只落在 AIC 侧。

## 2. 做了什么

- **修掉静态参考路径的一行 bug**：`T.simd.vadd(accumulated, value, full)` 中 `vadd` 非原地、结果被丢弃（而 online 路径用的 `vmadd` 是原地）⇒ 此前「fp16 静态参考必红」的整套归因全部作废
- **tile-0 冻结参考**（参考值 = 第 0 个 tile 的掩码 max；margin 8→6）⇒ 3.12 → 2.866 ms
- **fp16 lcacc 重评**（参考值冻结后不再 rescale）⇒ 2.866 → 2.730 ms
- **M=128**（`M·key_tile = 128×128 = 16384` 正好等于 L0A 上限）⇒ 2.730 → **2.572 ms**
- 合计：3.5084 → **2.5200 ms**，MFU **20.00% → 27.85%**；M=128 与 M=64 逐位相同（`torch.equal`、max|d|=0）

## 3. 目录

| 路径 | 内容 |
|---|---|
| `MANIFEST.yaml` | 交付清单 |
| `验收报告.md` | 三维度结语 + 证据链接 |
| `kernel/SOURCE.md` | kernel 来源与 commit |
| `perf/` | MFU/MBU 数据与优化日志 |
| `precision/` | 精度对比结果 |
| `tests/` | 正确性用例与 bench |
