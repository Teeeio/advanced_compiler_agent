# GLAChunkFwdOp 候选实现说明（S3）

## 文件

| 文件 | sha256 | 说明 |
|---|---|---|
| `gla_training_fwd.py` | `8862b0a4c70cafd26c325098cdbee811f59dd9d402ad767c07fdcd4239ab34f9` | chunked GLA forward kernel（12-10 实现，已移植到当前 TileOps-ascend950 API） |
| `gla_chunked.py` | `38bce4b4511332a9ba678a0c04b56cb6dcff422e2ec1959c72e416a3ef5bcd08` | preprocessing / scores / output 等共享 kernel 构造 |

## 当前仓库 API 适配

- 命名空间由旧 `tileops._kernels.*` 改为当前 `tileops.kernels.*`。
- `AscendGLAChunkFwdKernel.forward` 返回 `(o, final_state)`（当前 manifest 两个输出）；每个 chunk 的状态栈保存为 `self._h_out` 供反向使用。
- `Kernel.__init__` 传入 `device_index`；通过 `tileops.backend.register_kernel_type` 注册 `GLAChunkFwdOp`。
- 依赖 TileLang Ascend 0.1.15、CANN 9.2.0、Python 3.12.9、torch 2.13.0+cpu、torch_npu 2.13.0.rc1。

## 加载与复现

在 `TileOPs-ascend950` 根目录的独立副本中：

```bash
cp candidate/gla_training_fwd.py src/tileops/kernels/ascend/linear_attention/gla_chunk_fwd.py
cp candidate/gla_chunked.py        src/tileops/kernels/ascend/linear_attention/gla_chunked.py
# 该基线另有一处重复注册 GLAChunkFwdOp：在隔离副本 kernels/ascend/__init__.py 去掉 sequence_modeling 聚合导入
```

随后用官方 Ascend runner 覆盖 8 个官方用例（train-2k/4k/8k/16k × fp16/bf16），预热 3 次、1 GiB flush、15 次采样设备时间并集；本轮开发口径未锁频。

限制：MFU 仍远低于 80% 目标；后续需融合 preprocessing/summary 或转 OpenTileIR。
