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

- 12-17 增量（commit `988326e1`，基于 `516ece56`）：新增 256-key 成对 KV 块路径（`_make_cube_lse_pair_kernel`）：
  两个 128-key 的 QK gemm 送入 256 列两遍 softmax，概率用 vsstb 直接写入 256 宽 compact NZ 缓冲
  （col0–127 与 col128–255 两个指针）；单个 K=256 的 PV gemm 每对 tile 只做一次 acc 更新与 softmax 簿记；
  奇尾 tile 走单块路径；首个 PV 直接写 acc（省零初始化与首轮 rescale）；group>=4 时 per_block=4。
  仅当 `S_kv % 256 == 0`、`S_kv >= S_q` 且 `S_q % span == 0` 走该路径，其余回退原 128-key kernel。
  - 同进程交错 A/B（6 manifest 用例，卡 2）：short 1.008–1.009×、long 1.114–1.117×、70b 1.092×、mha 1.090×；
    输出 max diff fp16 ≤4.9e-4、bf16 ≤2.0e-3，lse ≤9.5e-7；Runner 6/6 verified。
  - 官方 Runner（卡 2）：long 0.4108/0.4077 ms（56.48/56.92%）、70b 0.4143 ms（56.01%）、
    mha 0.4182 ms（55.48%）、short 0.1161/0.1175 ms（25.05/24.74%）；6 例平均 45.78%（12-16：41.42%）。
  - 分支：`op/attention/gqa-lse-perf-20261216-duanyingjun` @ `988326e1`；12-17b（commit `c30f1431`）对 `S_kv >= 1024` 使用 pad_odd（奇尾按 masked pair 走主流水，省去非流水单块尾路径；短序列保持单块尾路径），long 类再 +0.6–1.0%，官方 Runner long 57.5–57.7%、70b 57.5%、mha 55.8%、6 例平均 46.35%。
