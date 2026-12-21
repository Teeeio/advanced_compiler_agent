# 正确性用例

- `tests/ops/test_dsa_decode.py --tileops-device=npu -k 'not row_normalization'`：6 passed / 4 skipped（sm90-only 用例在本机跳过）；
  6 个 `test_dsa_decode_row_normalization` 为 CUDA-only 基线失败（`Torch not compiled with CUDA enabled`），与本 kernel 无关。
- 17 个 manifest 用例与 PyTorch 参考直接比对（`xiangmu/dsa-opt-20261215/verify_list.py` / `verify_spot.py`）：
  最终版 17/17 ok=True；worst max_abs 3.906e-3（bf16 容差 1.6e-2，fp16 有 padding 时容差 2e-3、实测 2.441e-4），
  详见 `precision/result.json`。
- 另测 synthetic causal / stride_kv=2 形状（sm90 跳过用例的等价形状）与参考比对通过；
  另测 head128 128-head skip kernel 边界（`verify_skip_edge.py` / `verify_skip_one.py`）：block 前缀空/后缀空/
  全空 padding、无效值 -1 / 2^30 / 混合 padding，均与参考一致（max_abs ≤ 7.8e-3，bf16 舍入级）。
- 已知限制：sparse 路径假设合法 top-k 槽位在合法范围内互异（manifest 生成器 `rng.sample` 保证）；
  skip kernel 依赖 host 侧 `indices.reshape(..., blocks, 128).amin(-1)` 的 `block_min`（仅 padding 可能出现的
  H=128 形状启用，其余用例不增加 host 开销）。
