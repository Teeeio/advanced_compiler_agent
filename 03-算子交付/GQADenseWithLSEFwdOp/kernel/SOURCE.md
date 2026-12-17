# kernel 生效件

- 来源：`TileOPs-ascend950-v010/src/tileops/_kernels/ascend/attention/gqa_lse.py`
- 基线：commit `d61439c3`（两段流水 + 头主序打包 + 可见块免掩码）
- 12-16 增量 1：GQA 共享度 `group >= 8` 且 tasks%4==0、≥4 波时 `per_block=4`
  （block 内连跑 4 个 `(b,hk,mt)` 任务摊销 dispatch）；`group <= 4` 保持 `per_block=2`。
- 12-16 增量 2（commit `516ece56`）：Cube softmax 改为两遍 + 行向量化簿记，概率用
  `vsstb` 直接写 compact NZ 布局（去掉 ND→NZ scatter 及其 scratch），finalize 用 1 次
  向量倒数，LSE 向量化计算；PV 块排在 QK/softmax 块之前使上一 tile 的 probs→L1 拷贝与
  当前 softmax 重叠。
  - 同进程交错 A/B（6 manifest 用例）：short 1.047–1.049×、long 1.084×、70b 1.046×、
    mha 1.090×；输出 max diff ≤2e-3（bf16）/1e-3（fp16），lse diff ≤1e-6。
  - 官方 Runner 6/6 verified；long / 70b / mha MFU 50.2–51.2%（11-30 基线 47–48%）。
- 分支：`op/attention/gqa-lse-perf-20261216-duanyingjun` @ `516ece56`（基于 `e7a1b3df`）。
