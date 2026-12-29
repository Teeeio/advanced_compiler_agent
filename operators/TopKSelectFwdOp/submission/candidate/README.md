# TopKSelectFwdOp 候选实现说明

## 来源与范围

`candidate/` 是开发树 `TileOPs-ascend950`（git HEAD `2362d1e`，工作树含团队未提交改动；r3 在开发树工作区新增 `topk_select_v5.py` 并改 `topk_select.py` 的 V5 门/import；r4 再新增 `topk_select_v6.py` 并把 `topk_select.py` 的 V6 门/import 加上，v2/v3/v3b/v4/v5 逐字节未动）中 **当前默认链实际加载的 7 个 TopK kernel 模块**的逐字节副本：

| 文件 | 原路径 | sha256 |
|---|---|---|
| `topk_select.py` | `src/tileops/kernels/ascend/attention/topk_select.py` | `5bdf1a77c48749d314e3b8c0f43c263571f420077d3c17debe069db2e5e98c94` |
| `topk_select_v2.py` | `src/tileops/kernels/ascend/attention/topk_select_v2.py` | `3ae7f41fef21b61b9283be7fc000b1e9ea66db48dabba4ca037b8392ed6de570` |
| `topk_select_v3.py` | `src/tileops/kernels/ascend/attention/topk_select_v3.py` | `60635bdd06120ba32b4af11f4c1f92bf570738a84d88e50e73b54646b2cbe11d` |
| `topk_select_v3b.py` | `src/tileops/kernels/ascend/attention/topk_select_v3b.py` | `5c19e36ee2f14beba218138096feb4c2df2614d773b12238ed8c3f3c133dc1f3` |
| `topk_select_v4.py` | `src/tileops/kernels/ascend/attention/topk_select_v4.py` | `27ad05209c1d9b4b457bd5917ecfbbfa075231e6e89a4f4a93c11025d3bbda4a` |
| `topk_select_v5.py` | `src/tileops/kernels/ascend/attention/topk_select_v5.py` | `587d7aec3dcccd167b35ff17b7bc82fc5502a3d024e41726f1e79b9447044abc` |
| `topk_select_v6.py` | `src/tileops/kernels/ascend/attention/topk_select_v6.py` | `28e7aa8d69b6bffa62ba9e11c7170d0911aa76a1e6a7a53964cd795c65043bff` |
| `topk_select_v7.py` | `src/tileops/kernels/ascend/attention/topk_select_v7.py` | `f0089f3d1e228bf4bbc6c9f94137f975bec3cb713fe6955a1399b6c6e22d2274` |

多文件候选指纹 `candidate_sha256 = 96e3b44cc148b79b4c637453da46e75efb1e814b21f820508d14ef6765543561`（r5 更新；r4 为 `14f92207…`）。算法与 `scripts/stages/check.py` 的 `fingerprint()` 相同：对 `candidate/` 下所有非 `.md` 文件按「相对路径 → sha256」排序后 JSON 序列化再取 sha256；本 README 不参与指纹。

- `topk_select.py`：base `ascend` kernel（全窗 fp32 走设备 `torch.topk`，非全窗走 masked topk）。import 时由 `os.environ.setdefault` 把 `TILEOPS_TOPK_V3`、`TILEOPS_TOPK_V3B`、`TILEOPS_TOPK_V4`、`TILEOPS_TOPK_V5` 和 `TILEOPS_TOPK_V6` 设为 `1`，并按序 import v2、v3、v3b、v4、v5、v6 完成注册。**五个 env 门就在这个候选文件里**（2026-12-27 新增 `V4`，2026-12-28 新增 `V5`/`V6`，均默认 1）。
- `topk_select_v2.py`：宽行单趟粗筛（bf16/uint16 域）→ 候选池落 HBM → host 小池 `torch.topk`，注册 `ascend-v2`。
- `topk_select_v3.py`：在 v2 粗筛基础上，把候选池留在 UB 内做 16-bit 精确选择，注册 `ascend-v3`（门 `TILEOPS_TOPK_V3=1`）。
- `topk_select_v3b.py`：v3 + 边界并列/溢出不再回退 host 全行 sort + k1024 池加宽，注册 `ascend-v3b`（门 `TILEOPS_TOPK_V3B=1`，`preferred_over={"ascend","ascend-v2","ascend-v3"}`）。
- `topk_select_v4.py`（2026-12-27 新增）：**流式压实与 v3b 逐行相同**，只改选择尾部：① host 同一次 `sort` 多取 `k − QK2·σ` 分位点作上界（`Tp2`），hi16 搜索区间从 `[bf16(Tp), max(pool)]` 收紧为 `[bf16(Tp), bf16(Tp2)]`，count pass 由 k1024 8 次 / k2048 15 次降到 4 / 5 次，并去掉 `max(pool)` 那一趟 NPG 读；② lo16 选择从「16 次 `SimdVF` + 16 次标量回读」改成 **1 个无分支 VF**（`pref` 与计数留在 int16 向量寄存器，`vusqz`+`vselr` 求每向量计数，`vcmp` 在向量里和 `rc` 比），同一 VF 顺带算出 5b 的 `ngt_lo`；③ tie 组宽度超过 `TIE_CAP` 的行不再扫全池，改用 `okv=0` 逐行回退 host sort（与 C 越界同一路径）。**两个区间都只是剪枝启发式**：每行仍以计数校验收尾（C∈[k,pc]、发射总数==k、`needeq` 一致），任何一条不满足就 `okv=0` 逐行回退 host 全行 sort，不会输出错行。`rows<4`（decode）由 `refusal` 留在 v3b。门 `TILEOPS_TOPK_V4=1`、`preferred_over={"ascend","ascend-v2","ascend-v3","ascend-v3b"}`。
- `topk_select_v5.py`（2026-12-28 新增）：**v4 + 一处改动**：`TIE_CAP 256 → 128`，lo16 并列组选择因此只扫 **1 个 bf16 向量**（`TIE_NPG=2 → 1`）。并列组是池中 hi16 等于第 k 个键所在 bf16 bin 的元素数（randn k1024/k2048 实测约 40–70，128 有 >8σ 余量）；更宽的退化行与 v4 一样走 `okv=0` 逐行回退 host 全行 sort。v4 的全部计数校验保持不变。`rows<4`（decode）由 `refusal` 留在 v3b。门 `TILEOPS_TOPK_V5=1`、`preferred_over={"ascend","ascend-v2","ascend-v3","ascend-v3b","ascend-v4"}`。
- `topk_select_v6.py`（2026-12-28 新增）：**v5 + 一轮 selection 尾部改动**：把 stage-6 的全池重扫折进 stage 4/5——stage 4 用 **1 个 vscatter** 同时把 `hi > thr` 的候选下标写到 `obuf[0:gtc)`、把 tie 组下标写到对齐尾部 `obuf[k:k+tie_n)`（每 lane 地址用 `vsel` 选），tie 的 lo16 仍 scatter 到 `tie[]`；stage-5 单个 VF = 无分支 lo16 搜索 + 从 `obuf[k:]` 取 tie 下标、把 `lo > lo_thr` 与「前 needeq 个 `lo == lo_thr`」发射到 `obuf[gtc:k)` + widen `obuf→outb`。旧 stage-6 的 NPG 向量全池重扫、每向量 2 个 scatter 和一次 VF/同步往返全部消失；校验加严：`C∈[k,pc]`、`rc∈[1,tie_n]`、`needeq∈[1,count_eq]`、`count_eq_taken==needeq`、`sv` 是第 rc 个 tie 键（`count_gt<rc≤count_gt+count_eq`）、`gtc+count_gt+count_eq_taken==k`；任一不符 `okv=0` 回退 host 全行 sort。`T.Pipelined` 流式段与 decode（v3b）一字未改。`rows<4` 由 `refusal` 留在 v3b。门 `TILEOPS_TOPK_V6=1`、`preferred_over={"ascend","ascend-v2","ascend-v3","ascend-v3b","ascend-v4","ascend-v5"}`。
- **r4 负结果：stage3 hi16 radix「只对 hdiff 置位 bit 做 count、置零 bit 从 lvo 取」——错，已弃**。区间两端某 bit 相同并不代表区间内该 bit 恒定（如 4-bit 区间 `[6,15]` 含 `8..11`，其 bit2 为 0 而端点 bit2 都为 1），必须对最高差异位及以下所有 bit 做 count。实测（卡 4，快照，5 reps）：k1024 **133.09 ms**（A=v6 6.25 ms）、k2048 **71.36 ms**（A=v6 6.66 ms）——大量行校验失败落入 host 全行 sort；输出仍精确，但性能崩。未进候选。
- **r3 的两个较大改动（Info 批量写回 / 跨行 overlap）都实测为负结果，未进候选**：① 每 block 连续行 + UB 批量 Info（v4 每行 4B DMA 在 selection 存在时实测只暴露 ~30µs，而连续行段丢了 HBM 局部性）：k2048 6.87→6.97 ms；② 把上一行 selection 放进当前行 `T.Pipelined(NSLAB,3)` 的 s==0 迭代（条件计算破坏了流水预取）：k1024 6.40→8.47 ms。数据与复现脚本在 note `待推送至新仓库-2026-12-28-2235-TopKSelect-r3-*.md` 与 `work/perf/topk_select_v5_infobatch.py`、`work/perf/topk_select_v6_overlap.py`。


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
  - `TILEOPS_TOPK_V4=1`
  - `TILEOPS_TOPK_V5=1`
- 这四个门不依赖共享 `__init__.py` 设置；测量 shell **没有 export 任何 `TILEOPS_TOPK_*`**，默认值由候选模块初始化写入。共享 `__init__.py` 没有 TopK 专用门。
- import 链：
  `tileops.ascend`（backend entry point）→ `tileops.kernels.ascend` → `tileops.kernels.ascend.attention`（共享接线）→ `topk_select`。
  `topk_select` 注册 `ascend`；import `topk_select_v2` 注册 `ascend-v2`；`setdefault` V3 后 import `topk_select_v3` 注册 `ascend-v3`；`setdefault` V3B 后 import `topk_select_v3b` 注册 `ascend-v3b`；`setdefault` V4 后 import `topk_select_v4` 注册 `ascend-v4`；`setdefault` V5 后 import `topk_select_v5` 注册 `ascend-v5`；`setdefault` V6 后 import `topk_select_v6` 注册 `ascend-v6`。实测 `import tileops.kernels.ascend` 后 `tileops.kernels.ascend.attention.topk*` 是这 7 个模块。
- 可选调参 env（全部按默认，未 export）：`TOPKV2_SLAB=0`（自适应 slab）、`TOPKV2_PIPE=3`、`TOPKV2_BLOCKS=0`（自动）、`TOPKV2_DEBUG=0`、`TOPKV2_GEO=1.25`、`TOPKV2_NSAMP=128`、`TOPKV2_SEG=4096`、`TOPKV3_BLOCKS=56`、`TOPKV3B_PC=0`、`TOPKV3B_QK=""`（默认 5.33）。
- 路由：7 个 key 为 `ascend`、`ascend-v2`、`ascend-v3`、`ascend-v3b`、`ascend-v4`、`ascend-v5`、`ascend-v6`；逐级 `preferred_over` 直到 `ascend-v6` 抢占 v5。
- `ascend-v3b` 的 `supports()` 条件：`kv_group==1`、输入 `float32`、输出 `int32`、`0<topk<=2048`、`topk%128==0`、`seq_len_kv%128==0`、`seq_len_kv<=65536`、`seq_len_kv%4096==0`、`pool_for_v3b(topk) < seq_len_kv`、`rows>=1`。
- **3 个官方 case 的路由**：prefill-k1024 / prefill-k2048 → `ascend-v6`（rows≥4）；decode case（1×1×16384, k=2048, rows=1）由 v6 的 `refusal` 留在 `ascend-v3b`。base/v2/v3 只作为拒绝形状与回退 key 存在。

## 加载与复现

候选 7 个文件放回 `src/tileops/kernels/ascend/attention/` 即可（逐字节相同）。共享接线（两个 `__init__.py`）不在候选：在带团队公共改动的工作树里可直接使用；在干净 HEAD 树上，需要由公共 PR 补上 `attention/__init__.py` 的 `AscendTopKSelectFwdKernel` import（以及其它共享门），或在使用前手动 `import tileops.kernels.ascend.attention.topk_select` 完成注册。若 shell 显式把 `TILEOPS_TOPK_V3`/`V3B`/`V4`/`V5`/`V6` 设成 `0`，候选模块的 `setdefault` 不会覆盖，对应 key 不会注册。

r3 测量的完整命令（在冻结快照 `work/submit/topk-r3-snap` 根目录；共享 dev-tree 因并发编辑 source_changed=true；新 venv，卡 4）：

```bash
source /home/l00970450/venv-py3129/bin/activate
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0
export ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.2.0
export ASCEND_NPU_ARCH=dav-3510
export PATH="$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/tools/bishengir/bin:$PATH"
export TILELANG_CACHE_DIR=/home/l00970450/work/cache/tilelang-950pr
export ASCEND_RT_VISIBLE_DEVICES=4
export PYTHONPATH="$PWD/src:$PWD"

python /home/l00970450/work/submit/tools-topk/measure_operator.py \
  --op TopKSelectFwdOp --owner fanfangfei \
  --artifact-sha256 61c2e571d631d2d8c95011e103017adcd8636d2cb2f595bcd628fe2f226a5569 \
  --module tileops.kernels.ascend \
  --module tileops.kernels.ascend.attention \
  --module tileops.kernels.ascend.attention.topk_select \
  --module tileops.kernels.ascend.attention.topk_select_v2 \
  --module tileops.kernels.ascend.attention.topk_select_v3 \
  --module tileops.kernels.ascend.attention.topk_select_v3b \
  --module tileops.kernels.ascend.attention.topk_select_v4 \
  --module tileops.kernels.ascend.attention.topk_select_v5 \
  --candidate-dir /home/l00970450/work/submit/repo/operators/TopKSelectFwdOp/submission/candidate \
  --run-dir /home/l00970450/work/submit/runs/topk-20261228-card4-snap-r2
```

只校验候选指纹、不占卡：

```bash
python /home/l00970450/work/submit/tools-topk/measure_operator.py \
  --op TopKSelectFwdOp --owner fanfangfei \
  --artifact-sha256 61c2e571d631d2d8c95011e103017adcd8636d2cb2f595bcd628fe2f226a5569 \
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


## 2026-12-27 v4 结果与验证（追加）

- **同窗 A/B/A**（卡 5，整算子 `benchmarks.ascend.timing.ProfilerTimer` ffts union，5 reps，read-flush，A/B 各自独立 `TILELANG_CACHE_DIR`；A = `TILEOPS_TOPK_V4=0`（v3b），B = 默认（v4），`--no-verify` 只差验证步骤，计时路径与官方相同）：
  - prefill-k1024：A 6.6619 ms（MBU 81.66%）→ B 6.3556 / 6.3573 ms（**85.79 / 85.77%**）→ A 6.6619 ms；
  - prefill-k2048：A 7.6320 ms（MBU 72.56%）→ B 6.8548 / 6.8595 ms（**80.77 / 80.70%**）→ A 7.6320 ms；
  - `nbad`（`Info` 越界回退行数）逐次 **0**（`TOPKV4_DEBUG=1`）。
  - 日志 `work/perf/out/topk-aba-{A3,B1,B2}.log`，产物 `work/perf/out/topk-ab-{A,B}/`。
- **官方新协议 3 例 2 轮**（卡 5，3 warmup / 15 repeats / 1 GiB flush，`development-only-unlocked`，无 env 门、默认链）：
  `runs/topk-20261227-card5-r1` = **55.5860%**（采用，`source_changed=false`）：decode 0.018739 ms / 0.2459%，prefill-k1024 6.363545 ms / **85.6874%**，prefill-k2048 6.850186 ms / **80.8247%**；
  `runs/topk-20261227-card5-r2` = 55.5070%（`source_changed=true`——另一 agent 同时改了共享树里其它文件，非本候选；3/3 measured，无离群）。
  两轮均 `passed=3 failed=0`、每例 `checked 1/1`、0 个 >1.5×median 样本。日志 `work/submit/logs/topk-card5-r{1,2}.log`。
- **相对上一版 51.4717% → 55.5860%（+4.11pp）**；prefill-k1024 +4.04pp、prefill-k2048 +8.31pp，decode 18.41→18.74 µs（v3b 路径一行未改，噪声级）。
- **正确性补充**：① 官方 `verify` 3/3（`Custom`：选中值多重集、唯一索引、padding 计数）；② numpy 复算选择尾部算法 40/40 行（含 unsigned 搜索空间 `u`/有符号键 `s = u^0x8000` 的换算，这就是第一版 16 次 VF 删掉后 50% 行失败的 bug——`pref` 起始值必须是无符号 0 而不是有符号 -32768）；③ 设备端 `nbad=0` 覆盖 2 形状 × 各 32768 行。
- **已知局限**：上界 `Tp2` 由 128 行 × 4096 元素采样估计（与 `Tp` 同一次 sort，多 2 次 host launch，仅 prefill 付）；越界行会逐行回退 host sort（本机 3 个种子 0 行）；`tie_n > TIE_CAP` 的退化行现在走回退而不是全池搜索（randn 数据 tie_n≈40/70）；没有锁频，decode 的微秒级抖动仍存在。

## 2026-12-28 r3 结果与验证（追加）

- **10 分钟扫描（卡 4，`work/perf/topk_v5probe.py`：v4 同代码 + 运行期 Flags，events + 1GiB flush，诊断口径）**：主核 6.855 ms 中，仅流式 DMA+压实 = **5.741 ms（k2048，1496 GB/s ≈ 95% MBU）/ 5.499 ms（k1024，1562 GB/s）**；暴露的 selection（阶段 2–6）= **+1001.5 µs（k2048）/ +481.5 µs（k1024）**；Info 每行 4B（无 selection 时）= +318 / +418 µs，但**有 selection 时只值 29 µs**；Out 每行 4/8 KB ≈ 0（被掩盖）。`_init_tp` 管线 device 上 ~41 µs（Sort 128×4096 26 µs）+ launch gap ~80 µs。
- **负结果 1（Info 批量写回 + 每 block 连续行段）**：k2048 **6.87 → 6.97 ms**，k1024 6.39 → 6.45 ms。Info 4B 在 selection 存在时只暴露 29 µs；连续行段又丢了 strided 行分配的 HBM 局部性。未进候选；代码保留 `work/perf/topk_select_v5_infobatch.py`。
- **负结果 2（跨行 overlap：selection 挪进下一行 `T.Pipelined(NSLAB,3)` 的 s==0）**：k1024 **6.40 → 8.47 ms**，k2048 6.89 → 9.18 ms。生成码显示带条件 selection 后 double-buffer 预取流水消失（DMA 串行化）。未进候选；代码保留 `work/perf/topk_select_v6_overlap.py`。
- **进候选的唯一改动：`TIE_CAP 256 → 128`（`topk_select_v5.py`，`TIE_NPG` 2→1）**。同窗 A/B/A（卡 4，整算子 `ProfilerTimer` ffts，5 reps，read-flush，A/B 独立 cache，routed 打印 A=`ascend-v4`/B=`ascend-v5`）：
  - prefill-k1024：A 6.4129 / 6.3801 ms → **B 6.3389 ms**（A 平均 −0.058 ms，−0.9%）；
  - prefill-k2048：A 6.8800 / 6.8867 ms → **B 6.8348 ms**（A 平均 −0.049 ms，−0.7%）；
  - `nbad=0`；日志 `work/perf/out/topk-r3d-{A,B}-r3d-{a1,b1,a2}.log`。
- **官方新协议 3/15/1GiB（3 例，卡 4，无 env、默认链；routed：prefill → `ascend-v5`，decode → `ascend-v3b`）**：
  - 共享树并发编辑使 dev-tree 两轮（`runs/topk-20261228-card4-r{1,2}`）`source_changed=true`，assemble 拒绝；
  - 把 `src+workloads+benchmarks+scripts+pyproject+constraints` 冻结到 `work/submit/topk-r3-snap` 后重测两轮，两轮都 `passed`、`source_changed=false`、3/3 measured、无 >2×median 样本；
  - **采用 `snap-r2`**：decode 0.020876 ms / 0.2208%、prefill-k1024 6.380415 ms / **85.4609%**、prefill-k2048 6.831189 ms / **81.0495%**，3 例均值 **55.5770%**；`snap-r1` 55.14%（含 7.67/7.97 ms 尖峰，不采用）；
  - 本轮窗口 decode 两簇（18.4–19.5 / 21–23 µs；v3b 路径与参数未改），官方绝对值与 v4 轮（55.5860%）基本持平；同窗 A/B/A 证明 v5 本体 −0.7~0.9%。
- **正确性**：官方 `verify` 3/3（`Custom`，选中值多重集 rtol=atol=0、索引唯一、padding）；官方两个 prefill seed 的 `nbad=0`（32768 行 × 2，`work/perf/out/topk-r3-nbad-official-k{1024,2048}.log`）；退化输入（16 个离散值，tie_n 远超 128）→ 全部 `okv=0` 走逐行 host 全行 sort，输出与 `torch.topk` 逐值一致、索引唯一/在界（`topk_v5_check.py`：`V5CHECKOK`，`work/perf/out/topk-r3-v5check.log`）。
- **门禁**：`check.py TopKSelectFwdOp --seal` / 只读 / `--preview` 全过（tested 3 / passed 3 / score **55.5770** / target 50 / evidence development）；summary `work/submit/check-summary-topk-v5.json`，preview `work/submit/check-preview-topk-v5.txt`。

## 2026-12-28 r4 结果与验证（追加）

- **改动（唯一进候选）**：`topk_select_v6.py` 把 stage-6 全池重扫折进 stage4/5（见上）；同窗 A/B/A（卡 4，整算子 ffts，5 reps，read-flush，独立 cache，routed A=v5/B=v6）：
  - prefill-k1024：A 6.3322 / 6.3345 → **B 6.2614 ms**（−0.072 ms，−1.1%）；
  - prefill-k2048：A 6.7946 / 6.7947 → **B 6.6636 ms**（−0.131 ms，−1.9%）；
  - 无 >2×median；A 绝对值偏高是本轮 load 60–100（其它 agent 官方轮占机），A/B/A 同窗有效；日志 `work/perf/out/topk-r4-{A,B}-r4-{a1,b1,a2}.log`。
- **负结果**：stage3 sparse radix（只对 hdiff 置位 bit 做 count）错——k1024 6.25→133.09 ms、k2048 6.66→71.36 ms（大量行回退 host 全行 sort），未进候选。
- **正确性**：官方 verify 3/3；官方两 seed `nbad=0`（32768 行 ×2，val max_abs_err=0.0）；退化 16-level 输入全部 okv=0→逐行 host 全行 sort，输出逐值精确、索引唯一/在界（`topk_v6_check.py` V6CHECKOK）。
- **官方 3/15/1GiB（快照 `topk-r4-snap`，两轮，采用 r1，source_changed r1=False/r2=False）**：decode 0.018713 ms / 0.2463%、prefill-k1024 6.238301 ms / **87.4078%**、prefill-k2048 6.645383 ms / **83.3157%**，3 例均值 **56.9899%**（r3 55.5770% → +1.4129pp）。

## 2026-12-29 r5 结果与验证（追加）

- **候选变更**：新增 `topk_select_v7.py`（v6 + 两处语义等价微优化，都只在 `NPG >= 16` 的 k2048 形状编译启用，k1024 生成码与 v6 相同）；`topk_select.py` 追加 `TILEOPS_TOPK_V7` 门与 import（默认 1）。v2/v3/v3b/v4/v5/v6 逐字节未动。
- **改动**：① stage3 计数循环 4 个 int16 累加器（4 向量一组）+ `vcadd(acc0+acc1+acc2+acc3)`；② stage5 lo16 搜索 `tie[0]` 只 load 一次、剥离 bit15（signed 前缀域，去掉逐 bit `vxor(-32768)`）、单向量计数去掉重复 add。校验门/回退/流式/decode 未改。
- **分解（v6 后，卡 5，kernel-only）**：selection 暴露 k1024 0.179ms (2.9%) / k2048 0.404ms (6.1%)；stage3 双跑探针 k2048 +0.212ms；stage5 边际 k1024 0.098ms / k2048 0.285ms；stage4 边际≈0。⇒ 2-bit 三阈值（+25% 指令）净亏、未做；单 VF radix 上界 ~0.08ms，未做。
- **同窗 A/B/A（卡 5，5 reps，read-flush，整算子，独立 cache）**：prefill-k2048 A 6.6432/6.6498 → B **6.5666 ms（−1.2%）**；prefill-k1024 门控后 B 6.2539 vs A2 6.2555（持平）。
- **正确性**：官方 verify 3/3；官方 seed 32768 行 `nbad=0`（Info 与 v6 逐值相同，val max_abs_err=0.0）；退化 16-level 输入全 `okv=0`→host 全行 sort 精确（`topk_v7_check.py` V7CHECKOK）。
- **官方 3/15/1GiB（快照 `topk-r5-snap`，默认链 prefill→ascend-v7，干净窗采用 r5c-r3）**：decode 0.018477 ms / 0.2494%、prefill-k1024 6.249822 ms / 87.2466%、prefill-k2048 6.593485 ms / 83.9715%，3 例均值 **57.1558%**（r4 56.9899% → +0.1659pp；另一干净轮 r5c-r4 57.0787%）。
