# PagedKVCacheWriteFwdOp OpenTileIR 候选复现说明

路线：OpenTileIR（Triton + OpenTileAS）。算法：把 token 行 `k`/`v` 按 `slot_mapping[n]` 原地写入分页缓存 `k_pages`/`v_pages`；`slot=-1` 跳过；16-bit cache 直接拷贝，FP8 E4M3 cache 存 `clamp(x/scale, -448, 448)` 后按 torch RNE 语义转换（保留 NaN，有限溢出与 ±inf 饱和到 ±448）。

`paged_kv_cache_write.py` 实现：
- `_kv_write_split`（R=8/16）：每个 program 处理 R 个 token，拆成两个 R/2 半块；每半块每池用一次 2D DMA 读连续 `[R/2, W]` tile（`W=H_kv*D` 为 `tl.constexpr`）；FP8 时用向量 pipe 精确 fp32 除法 + 比较式 `where` 链 clamp + `ftof fp8e4nv`；用 `triton.language.extra.ascend.extension.extract_slice` 取行并在逐行 `slot >= 0` 分支中写回。半块 A 转换、写回与半块 B 的加载/转换部分重叠。
- `_kv_write_tile`（R=1/2/4）：同上但单块，适配 decode/gpt-oss/odd 等小形状。
- `_kv_write_generic`：任意形状回退（非 2 的幂行宽、N 不整除、N=1、混合 `-1`）。
- R 选择见 `_pick_r`：16-bit N≥128→16、16≤N<128→4、否则 1；FP8 N≥8192→16、512≤N<8192→8、64≤N<512→4、否则 1；带 UB 150 KB 保护。本轮按 950PR 实测把 gpt-oss N=256 从 R=8 提到 R=16，并把 qwen3 FP8 N=4096 从 R=16 降到 R=8。

## 依赖与加载

- Ascend950PR_9579；CANN 全组件 9.2.0；Python 3.12.9、torch 2.13.0+cpu、torch_npu 2.13.0.rc1、TileLang 0.1.15；OpenTileAS `7b100c8`、OpenTileIR `f445126`、OpenTileConverter `940c611`。
- OpenTileIR 编译器需应用 `OPENTILE_COMPILER.md` 中的 3 处 OpenTileAS 改动并清理 Triton 缓存。
- 将本目录加入 `PYTHONPATH`；`opentile_runner.py` 的 `factory(op_name, case)` 返回 `opentile` 标签的 `benchmarks.api.Implementation`，对 `k_pages`/`v_pages` 使用私有副本并在每轮前恢复（实现原地写两池）。
- 核对实际加载路径：`PYTHONPATH="$candidate" bash scripts/setup/opentile/ot.sh run python -B -c 'import opentile_runner; print(opentile_runner.__file__)'`。

## 复现步骤

在仓库根目录、已按 `docs/guides/opentile.md` 配置好 OpenTile 环境并确认目标 950PR 的卡上运行：

```bash
candidate=operators/PagedKVCacheWriteFwdOp/submission/candidate
export PYTHONPATH="$PWD/$candidate${PYTHONPATH:+:$PYTHONPATH}"
# 官方 Verify（不占正式计时器）
python -B scripts/benchmark_ascend.py --run-dir runs/pkv_verify --owner duanyingjun \
  --op PagedKVCacheWriteFwdOp --implementation-factory opentile_runner:factory --verify-only
# 正式计时需按 docs/reproduce.md 预约并传 --clock-config
python -B scripts/benchmark_ascend.py --run-dir runs/pkv_run --owner duanyingjun \
  --op PagedKVCacheWriteFwdOp --implementation-factory opentile_runner:factory \
  --clock-config <clock-config.json>
```

FP8 用例的官方参考在 torch_npu 上会因 `index_put` 不支持 `float8_e4m3fn` 失败，`/`isclose` 也不支持该 dtype；本次证据在 FP8 分支用 uint8 字节视图完成同一 gather/scatter 和逐字节比较（数值等价，容差 0 未放宽）。

## 用例与计时口径

官方 7 例全部验证通过（`max_abs_err = 0.0`，输出数 2/2，输入保持检查通过）。计时：1 GiB 刷洗、预热 3 次、采样 15 次、`mean_device_busy_union_ms`，未锁频，协议 `development-only-unlocked`。7 例等权平均 MBU 48.40%（prefill 169.98%、qwen3-fp8 73.22%、fp8-fp16 39.84%，其余受启动地板限制），平均耗时 6.97 微秒，未达 90% 目标。

## 已知限制

- 小形状（decode/gpt-oss/odd）耗时 1.6–2.7 µs，主要受 OpenTile kernel 启动/派发固定开销（空 kernel 实测约 0.42+0.015·blocks µs）限制，提升空间有限。
- 同条件旧路线 AscendNPU-IR 候选实测约 48.5–49.3% MBU，高于本候选约 1.6–2.3 个百分点；旧路线未达 70%，按团队路线规则本轮仍提交 OpenTileIR。
- FP8 转换被 OpenTileAS outline 为 SIMD VF（64-lane f32 循环，`aiv_vec_time` 约占 60–75%）；Triton 前端无法触发 SIMT VF（`compile_mode=simt` 在编译器内部对动态 shape/fp8 cast 崩溃），与旧路线 SIMT VF 有约 10% 差距。`multibuffer=True` 在多 buffer 组时会插入 `PIPE_ALL` barrier，故关闭。
- 仅支持连续输入（op 层已 contiguous）与 `H_kv*D` 为 2 的幂的快速路径，其余走通用核。
