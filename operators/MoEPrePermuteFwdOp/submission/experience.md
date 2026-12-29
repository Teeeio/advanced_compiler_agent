## 优化原理

`MoEPrePermuteFwdOp` 是 MoE 路由前的纯搬运/gather-scatter（manifest flops=0，MFU 无定义，只看 MBU/时延）。当前 12-02 版对 `pre_permute.py` 做了 kernel 侧合并/向量化以降低每次调用设备时间与重复搬运：ds-v3-t100 的 kernel 搬 12.9 MB 用时 9.35 µs，约 1.38 TB/s（设备 MBU 88–92%），prefill 设备相对库内 2.34×、高带宽 ds 1.16×、decode 1.19×；host 每调用由 28.47 µs 降到 27.45 µs。

## 实测结果

历史开发口径（旧峰值 1.586 TB/s，bench5 7/7 verified，卡 7，12-02）：框架 average MBU events **6.42%** / cont **8.81%**；带宽型用例 `ds-v3-ep8-t100-float16` 24.77% / 29.67%（events/cont）。设备口径 kernel `ds-v3-t100` 9.35 µs / 12.9 MB ≈ 1.38 TB/s → **设备 MBU 88–92%**。对照库内：设备 prefill 2.34×、ds 1.16×、decode 1.19×；host 28.47→27.45 µs。正确性：pytest 28 passed，bench 7/7 verified。

## 局限与回退

- 框架读数被 host 派发地板（27.45 µs）限制，7 例平均 MBU 无法到 90%；纯搬运算子需要减少 host 侧 Python/launch 开销才能提升平均值。
- 设备 MBU 88–92% 已接近 1.6 TB/s HBM 上限；16 个官方用例中有多个小 t 用例（decode/t32）带宽利用率天然低。
- 本算子 flops=0，按旧 MFU 口径无意义；新 catalog 已按 MBU 统计。尚未按新 3/15/1 GiB 协议复测。

## 下一步

用官方 runner 对 `decode-t32-bfloat16`、`prefill-t512-bfloat16`、`ds-v3-ep8-t100-float16` 做 verify + 计时；评估用 C++/图捕获降低 host 派发是否在验收边界内，否则按计划转 OpenTileIR。

---

本提交为 S1（仅代码候选，未附本轮官方协议实测）。以上历史数据仅用于版本选择与追溯。
