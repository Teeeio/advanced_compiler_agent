# kernel 生效件

- 来源：`TileOPs-ascend950-v010/src/tileops/_kernels/ascend/attention/gqa_lse.py`
- 提交：`c42dada6`（branch `op/attention/gqa-lse-perf-20261216-duanyingjun`，基于 `0737bfed`）
- 最终实现为 128-key 单 tile Cube kernel（`_make_cube_lse_kernel`）：
  - QK/PV 使用显式 L0A/L0B 操作数（`qk_a/qk_b`、`pv_a/pv_b`，各 32 KB，占满 L0A/L0B 64 KB），
    避开 L1 输入 `ascend_gemm_l1` 模板单 sub-K 的 L0 串行锁，使 L1→L0 (MTE1) 与 MAC 重叠；
  - Q 的 L1→L0A 拷贝提到任务级（每 task 一次），KV 循环内只拷 K/V；
  - 两遍 SIMD softmax：unmasked 路径 pass1 只取 raw 行最大、pass2 缩放+exp，不回写 `sc`；
    概率用 `vsstb` 直写 compact NZ；
  - 首个 PV 直接 `dual_copy(pv, acc)`，跳过 acc 零初始化与首轮 `vmadd`；
  - `group >= 4` 时 `per_block = 4`（`tasks % 4 == 0` 且 `tasks >= 4*4*28`），否则 2/1。
- 实测（相对 516ece56 同进程 A/B，卡 2/3，24 轮中位数）：
  short-f16 0.0963→0.0859 ms（1.121×）、short-bf16 0.0963→0.0860（1.120×）、
  long-f16 0.4265→0.3667（1.163×）、long-bf16 0.4257→0.3658（1.164×）、
  70b-bf16 0.4153→0.3613（1.149×）、mha-bf16 0.4290→0.3739（1.147×）；
  显式 L0 单 tile kernel 在全部 6 用例上快于 12-17 早期的 256-key 成对 kernel
  （`988326e1`/`c30f1431`），后者已从最终实现移除。输出与 516ece56 逐位一致
  （o/lse max diff 0；fp16/bf16）。
- 官方 Runner（卡 2，单轮，6/6 verified）：short-f16 0.1145 ms/25.39%、short-bf16 0.1131/25.69%、
  long-f16 0.3991/58.15%、long-bf16 0.3885/59.73%、70b 0.3846/60.33%、mha 0.3940/58.89%；
  6 例平均 **48.03%**，MBU 17.97%。
- 额外验证：group=1/2/4/8、causal/non-causal、S_q=384<S_kv=1024、Sq=300/150 回退逐行/软路径、
  Skv=256/512/768/1024 全部与 FP32 参考 allclose 通过。

- 12-17b（commit `c42dada6`）：masked softmax 的 causal mask 改为 `vci` lane ramp + `vcmps(idx, vis)`，
  去掉每行两次 `update_mask` 及其 clamp 标量运算；`vis_base` 在行循环外计算一次后传入，行内只做一次加法。
  输出不变；A/B short 1.07×（0.0858→0.0797 ms）、long 1.03×（0.3684→0.3572 ms）、mha 1.02×。
  官方 Runner（卡 2，6/6 verified）：short-f16 0.1079 ms/26.94%、short-bf16 0.0997/29.15%、
  long-f16 0.3847/60.32%、long-bf16 0.3797/61.10%、70b 0.3734/62.14%、mha 0.3863/60.06%；
  6 例平均 **49.95%**，MBU 19.01%。
