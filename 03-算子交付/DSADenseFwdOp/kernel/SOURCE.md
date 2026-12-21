# kernel 生效件

- 来源：`TileOPs-ascend950-v010/src/tileops/_kernels/ascend/attention/dsa_decode.py`
- 提交：工作树未提交改动（12-11 从快照 `df17f7b5` 恢复的 dense Cube 修复版 + 12-15 三轮优化）
- 12-15 改动：
  1. dense 路径 `build_bias`：SimtVF 串行逐条 global 读 indices → 一次 DMA 搬入 shared
     + `T.Parallel(topk)` 带 valid 判断的 scatter；
  2. 新增 `_make_sparse_kernel`（64 heads/task：按 top-k 槽位 gather、softmax mask 现算、显式 L0A/L0B
     QK/PV、跨 KV block 两段式软流水 + sub/sub-K `T.Pipelined(2)`）覆盖全部 manifest 形状；
  3. 新增 `_make_sparse128_kernel`（H=128 用例：128 heads/task，KV gather/散列流量减半，
     M=128 GEMM；为装进 248 KiB UB，score/partial 共用 float tile、probabilities 与输出 tile 复用，
     single-buffer gather；d576-h128 进一步用 N=64 ping-pong `v_l0b0/1 + out_l0c0/1` 重叠 PV MTE1/MAC/fixpipe；
     每任务一次 `prepare_inv` 预计算倒数；head64 侧 finalize 融合为单 VF + 单次 dual_copy）；
  4. 新增 `_make_sparse128_skip_kernel`：接收每次调用 host 侧 `indices.reshape(B,S,blocks,128).amin(-1)`
     计算的 `block_min`，跳过所有槽位无效（`min >= seq_len_kv`）的满 padding block（pipeline 各阶段
     同步 guard），kv2k/kv4k 跳过 ~19–22% 空块；仅在 `is_causal and topk > min_visible` 或 `topk > seq_len_kv`
     的 H=128 形状启用（其余用例零额外 host 开销）；
  5. maskless softmax：masked bias 用 `MASK_FLOOR=-3e38`，`vexpdif` 自然下溢为 0，去掉逐行 2 条 `vsel`；
  6. 修复 padding 槽位 clamp 到同一行造成的 L2 热点（无效槽位散列到 safe row）；
  7. normalize：每行一次精确倒数（最后收敛为任务级 `prepare_inv`），替换每 chunk 一次除法。
- 说明：本目录为生效实现快照，可直接与本仓 `TileOPs-ascend950` 同名文件对照；
  12-15 增量补丁见同目录 `dsa_ascend950_20261215.patch`（基于 12-11 `df17f7b5` 版本，应用后逐字节一致）。
