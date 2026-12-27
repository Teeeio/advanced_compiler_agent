# TopKSelectFwdOp 候选实现说明

## 来源与范围

`candidate/` 是开发树 `TileOPs-ascend950`（git HEAD `2362d1e`，工作树含团队未提交改动；本次提交没有修改开发树 `src`）中 **当前默认链实际加载的 4 个 TopK kernel 模块**的逐字节副本：

| 文件 | 原路径 | sha256 |
|---|---|---|
| `topk_select.py` | `src/tileops/kernels/ascend/attention/topk_select.py` | `e3807e33cad095e935a1d1c43410e391d8bb2a32003f7e5aac1886bb2af47f58` |
| `topk_select_v2.py` | `src/tileops/kernels/ascend/attention/topk_select_v2.py` | `3ae7f41fef21b61b9283be7fc000b1e9ea66db48dabba4ca037b8392ed6de570` |
| `topk_select_v3.py` | `src/tileops/kernels/ascend/attention/topk_select_v3.py` | `60635bdd06120ba32b4af11f4c1f92bf570738a84d88e50e73b54646b2cbe11d` |
| `topk_select_v3b.py` | `src/tileops/kernels/ascend/attention/topk_select_v3b.py` | `5c19e36ee2f14beba218138096feb4c2df2614d773b12238ed8c3f3c133dc1f3` |

多文件候选指纹 `candidate_sha256 = dd5c932d7225801564912383e9a214e5d83f1a9132421c9015a586323162aed8`。算法与 `scripts/stages/check.py` 的 `fingerprint()` 相同：对 `candidate/` 下所有非 `.md` 文件按「相对路径 → sha256」排序后 JSON 序列化再取 sha256；本 README 不参与指纹。

- `topk_select.py`：base `ascend` kernel（全窗 fp32 走设备 `torch.topk`，非全窗走 masked topk）。import 时由 `os.environ.setdefault` 把 `TILEOPS_TOPK_V3` 和 `TILEOPS_TOPK_V3B` 设为 `1`，并按序 import v2、v3、v3b 完成注册。**两个 env 门就在这个候选文件里**。
- `topk_select_v2.py`：宽行单趟粗筛（bf16/uint16 域）→ 候选池落 HBM → host 小池 `torch.topk`，注册 `ascend-v2`。
- `topk_select_v3.py`：在 v2 粗筛基础上，把候选池留在 UB 内做 16-bit 精确选择，注册 `ascend-v3`（门 `TILEOPS_TOPK_V3=1`）。
- `topk_select_v3b.py`：v3 + 边界并列/溢出不再回退 host 全行 sort + k1024 池加宽，注册 `ascend-v3b`（门 `TILEOPS_TOPK_V3B=1`，`preferred_over={"ascend","ascend-v2","ascend-v3"}`）。

**未包含的内容**：

- 共享的 `src/tileops/kernels/ascend/__init__.py`（sha256 `7512e4a847cc9558a1af6ea58d42db1a58d1ca8aa1e3ce9ba192bbce807a9885`）。它是全算子默认链的入口（import 各 Ascend 子包），属于公共改动，未放入候选；其 sha 记录在 `environment.json.implementation_modules`（`tileops.kernels.ascend`）。
- 共享的 `src/tileops/kernels/ascend/attention/__init__.py`（sha256 `f75b1c03b8b9547cd65a0ec7bfe0b49d6698a2261e1443ddc477f9a24f037122`）。工作树在该文件里新增了多个算子的 import，其中 `from ...attention.topk_select import AscendTopKSelectFwdKernel` 是 TopK 进入默认链的接线；同属公共改动，未放入候选，其 sha 也记录在 `implementation_modules`（`tileops.kernels.ascend.attention`）。公共 PR 需要带上相应行；在干净 HEAD 树上也可由测量/使用方显式 import `tileops.kernels.ascend.attention.topk_select` 激活。
- 未改动的公共文件：`tileops/ops/attention/topk_select.py`（sha256 `29292218c0fe1866e5bb96e91ce115fa25633d9ca8e72acd4b2335b7ffe3e4b3`）与 `tileops/kernels/attention/topk_select.py`（sha256 `1442d9266de55cd9f3a39a6c24af1d881dc61a25fdebee1099d692a1c522e897`，含 `TopKSelectCall` / `TopKSelectFwdInterface`）。二者在 HEAD 已有，本轮未改，未放入候选。
- `topk_select_simd.py`：只由 base `ascend` kernel 的 forward 在「全窗 + `kv_group==1` + `topk<=64` + 行数×行宽 ≥ 4M」时懒加载。3 个官方 case 的 `topk` 是 1024/2048，永远不会 import 它，故不在候选；需要小 k smoke 形状的 SIMD 快路时另提，不能把本轮测量当作它的证据。
- 其它任何 `__init__.py` 的 env 门与缓存/二进制文件。

复现环境里 `tileops.kernels.ascend`、`tileops.kernels.ascend.attention`（两个共享 `__init__`）和上述 4 个模块都被本轮驱动显式 import 并记录 sha；`measure_operator.py` 只要求候选文件的 sha ⊆ 已导入模块集合，允许额外的共享模块。

## 默认链与 env 默认值

以下以 import 追踪（`import tileops.kernels.ascend` 后检查 `sys.modules` 与 `os.environ`）为准：

- **默认打开的门**（`topk_select.py` 末尾 `setdefault`，未设置时为 1）：
  - `TILEOPS_TOPK_V3=1`
  - `TILEOPS_TOPK_V3B=1`
- 这两个门不依赖共享 `__init__.py` 设置；测量 shell **没有 export 任何 `TILEOPS_TOPK_*`**，默认值由候选模块初始化写入。共享 `__init__.py` 没有 TopK 专用门。
- import 链：
  `tileops.ascend`（backend entry point）→ `tileops.kernels.ascend` → `tileops.kernels.ascend.attention`（共享接线）→ `topk_select`。
  `topk_select` 注册 `ascend`；import `topk_select_v2` 注册 `ascend-v2`；`setdefault` V3 后 import `topk_select_v3` 注册 `ascend-v3`；`setdefault` V3B 后 import `topk_select_v3b` 注册 `ascend-v3b`。实测 `import tileops.kernels.ascend` 后 `tileops.kernels.ascend.attention.topk*` 只有这 4 个模块。
- 可选调参 env（全部按默认，未 export）：`TOPKV2_SLAB=0`（自适应 slab）、`TOPKV2_PIPE=3`、`TOPKV2_BLOCKS=0`（自动）、`TOPKV2_DEBUG=0`、`TOPKV2_GEO=1.25`、`TOPKV2_NSAMP=128`、`TOPKV2_SEG=4096`、`TOPKV3_BLOCKS=56`、`TOPKV3B_PC=0`、`TOPKV3B_QK=""`（默认 5.33）。
- 路由：4 个 key 为 `ascend`、`ascend-v2`、`ascend-v3`、`ascend-v3b`；`ascend-v2` 抢占 `ascend`，`ascend-v3` 抢占 `ascend`/`ascend-v2`，`ascend-v3b` 抢占 `ascend`/`ascend-v2`/`ascend-v3`。
- `ascend-v3b` 的 `supports()` 条件：`kv_group==1`、输入 `float32`、输出 `int32`、`0<topk<=2048`、`topk%128==0`、`seq_len_kv%128==0`、`seq_len_kv<=65536`、`seq_len_kv%4096==0`、`pool_for_v3b(topk) < seq_len_kv`、`rows>=1`。
- **3 个官方 case 全部满足上述条件，3/3 路由 `ascend-v3b`**。decode case（1×1×16384, k=2048）也由 v3b 接管，不再走 base 的全窗 `torch.topk` 快捷路径；base/v2/v3 只作为拒绝形状与回退 key 存在。

## 加载与复现

候选 4 个文件放回 `src/tileops/kernels/ascend/attention/` 即可（逐字节相同）。共享接线（两个 `__init__.py`）不在候选：在带团队公共改动的工作树里可直接使用；在干净 HEAD 树上，需要由公共 PR 补上 `attention/__init__.py` 的 `AscendTopKSelectFwdKernel` import（以及其它共享门），或在使用前手动 `import tileops.kernels.ascend.attention.topk_select` 完成注册。若 shell 显式把 `TILEOPS_TOPK_V3` 或 `TILEOPS_TOPK_V3B` 设成 `0`，候选模块的 `setdefault` 不会覆盖，对应 key 不会注册。

本轮测量的完整命令（在 `TileOPs-ascend950` 根目录，新 venv，卡 6）：

```bash
source /home/l00970450/venv-py3129/bin/activate
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0
export ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.2.0
export ASCEND_NPU_ARCH=dav-3510
export PATH="$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/tools/bishengir/bin:$PATH"
export TILELANG_CACHE_DIR=/home/l00970450/work/cache/tilelang-950pr
export ASCEND_RT_VISIBLE_DEVICES=6
export PYTHONPATH="$PWD/src:$PWD"

python /home/l00970450/work/submit/tools-topk/measure_operator.py \
  --op TopKSelectFwdOp --owner fanfangfei \
  --artifact-sha256 dd5c932d7225801564912383e9a214e5d83f1a9132421c9015a586323162aed8 \
  --module tileops.kernels.ascend \
  --module tileops.kernels.ascend.attention \
  --module tileops.kernels.ascend.attention.topk_select \
  --module tileops.kernels.ascend.attention.topk_select_v2 \
  --module tileops.kernels.ascend.attention.topk_select_v3 \
  --module tileops.kernels.ascend.attention.topk_select_v3b \
  --candidate-dir /home/l00970450/work/submit/repo/operators/TopKSelectFwdOp/submission/candidate \
  --run-dir /home/l00970450/work/submit/runs/topk-20261227-card6-r3
```

只校验候选指纹、不占卡：

```bash
python /home/l00970450/work/submit/tools-topk/measure_operator.py \
  --op TopKSelectFwdOp --owner fanfangfei \
  --artifact-sha256 dd5c932d7225801564912383e9a214e5d83f1a9132421c9015a586323162aed8 \
  --candidate-dir /home/l00970450/work/submit/repo/operators/TopKSelectFwdOp/submission/candidate \
  --run-dir /tmp/topk-checkonly --check-only
```

期望：3/3 `measured`、每例 `checked_outputs == total_outputs == 1`、`source_changed=false`；采用轮等权均值 MBU 51.4717%（目标 50）。

## 官方用例与计时/正确性口径

3 个官方 case（`scripts/stages/cases.json`）：`ds-v32-topk-decode-b1`（1×1×16384, k=2048, declared 73,736 B）、`prefill-k1024`（1×32768×65536, k=1024, declared 8,724,414,464 B）、`prefill-k2048`（1×32768×65536, k=2048, declared 8,858,632,192 B）。`starts` 全 0、`ends` 全 `S_kv`（全窗）。

- 正确性：官方 `benchmarks.ascend.runner.benchmark_case` → `workloads.numerics.verify`，该 workload 的证据是 `Custom` 校验器：输出 shape/dtype、索引唯一性、padding（`S_kv`）数量与参考一致、选中值多重集排序后与参考逐元素相等（`rtol=0, atol=0`）。3 例均 `checked 1/1`，`unchecked_reason=null`。
- **`results.jsonl` 里的 `max_abs_err` 不是语义误差**：TopK 输出沿 topk 轴无序，verify 的 `max_abs_err` 是按位置逐元素比较得到的索引差（15536 / 65530 / 65531），而正确性由 `Custom` 校验器（排序后的选中值多重集）判定；`check.py` 只要求它非负，`None` 也可接受。
- 计时：官方 `benchmarks.ascend.timing.ProfilerTimer`，3 warmup / 15 repeats，每次 1 GiB flush，`mean_device_busy_union_ms`；`MBU = declared_bytes*1e5/(latency_ms*1.6e12)`。站点 guard 只认设备 0、本机也没有 `--clock-config`，因此协议如实记为 `development-only-unlocked`，不是 `ascend950-profiler-locked-v1`。
- 补充：`pytest tests/ops/test_topk_select_ascend.py -q --tileops-device npu`（进程内先 `import tileops.kernels.ascend`）4 passed，覆盖 base `ascend`/torch.topk 的小形状与 windowed 路径；官方 3 个 case 覆盖 v3b 路径。日志 `work/submit/logs/topk-pytest-ascend-card6.log`。

## 限制与回退

- 只有 3 个官方 case，且都是**全窗口**（`starts=0, ends=S_kv`）；非全窗口的语义只由 base 路径的补充测试覆盖，v3b 的 windowed 形状没有官方证据。
- v3b 只服务 `topk%128==0`、`S_kv%4096==0`、`S_kv<=65536`、`G==1`、fp32 输入的形状；其它形状会按 `preferred_over` 退回 v3/v2/base，`topk_select_simd.py` 的小 k 快路不在候选内。
- decode case 只有约 18.4 µs，MBU ≈ 0.25%，是 launch/短核地板；它把 3 例均值拉低约 33pp。若想让 3 例均值达到 90%，两个 prefill case 必须平均约 134.9% MBU（还要 decode≈70%），超过读+写的物理墙，因此 **90% 对这套 case 结构不可达**；本算子仓库目标是 MBU ≥ 50%。
- 回退：`TILEOPS_TOPK_V3B=0` 回退到 v3；再设 `TILEOPS_TOPK_V3=0` 回退到 v2；两者都 0 则只用 base `ascend`（官方 prefill-k2048 历史上约 9.3% MBU）。候选同时包含 v2/v3 是因为默认链会 import 它们（注册与继承），并不表示本轮实测选中了它们。
- 本轮没有改开发树、没有改 CANN/驱动；候选 sha 对应工作树内容而非 HEAD。开 PR 时需要由 lead 把 4 个新 kernel 文件与共享 `attention/__init__.py` 接线、共享 `kernels/ascend/__init__.py` 门一起带上。
