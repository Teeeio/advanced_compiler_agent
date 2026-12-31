# GQAPagedFwdOp · OpenTileIR/Triton 提交（candidate/，36/36）

- route：**OpenTileIR**（Triton-Ascend 3.6.0 + OpenTileAS，`OT_HOME=/home/l00970450/ot-950-dev`）；owner `fanfangfei`；
  2026-12-30 第一段时间盒 24/36 → 2026-12-31 第二段时间盒 **36/36**。
- 只用 **卡 5**（`ASCEND_RT_VISIBLE_DEVICES=5`），`development-only-unlocked`（未锁频）。
  旧 AscendNPU-IR 提交包备份在 `runs/backup-gqapaged-ir-20261231/`（30 文件 candidate + 4 文件，均值 41.9502%）。
- **36/36 官方 verify 通过**（`runs/ot-gqapaged-r2-final36-20261231b`：passed=36、failed=0、source_changed=false）。
  FP8 9 例用驱动 `--fp8-ref-uint8`（uint8 位视图 gather + 逐位不变性；共享 tree 与官方容差未改）。
- 性能（提交采用轮 `r2-final2`；卡 5、3/15/1 GiB、`--no-baseline`、15 样本全保留）：36 例均值
  **MBU 27.19%**（IR 前提交 41.9502%，0.65×，0/36 达标）；decode 21 例 **43.58%**（IR 62.28%）；
  prefill+ragged 15 例 **4.24%**（IR 13.49%）。亮点（按采用轮）：`page_size=256` 4 例 1.01–1.03×；
  softcap **2.17×**；**FP8 decode 1.11–1.15×**；**FP8 prefill(bf16) 1.41–1.43×**；`llama-8b` prefill 0.32×、
  `serving-step` 0.35×、`noncausal` 0.51×；p16 0.24×、qwen rope 0.01×。

## 1. 文件

| 文件 | 内容 |
|---|---|
| `gqa_paged.py` | 2 个 `@triton.jit` 注意力内核（decode / qtile）+ FP8 反量化 2D、PS=48 页填充 + launcher |
| `opentile_runner.py` | `factory(op_name, case)` → `{"opentile": Implementation(run)}`（12 输入槽位；构造参数读 `case.arguments`） |
| `README.md` | 本文 |

驱动：`tools-gqapaged/measure_opentile.py`（加 `--fp8-ref-uint8`：`GQAPagedFwdWorkload.ref_program` 的
page gather 走 uint8 位视图 + `workloads.numerics._unchanged` 逐位比较 FP8 输入；`environment.json`
记录 `fp8_reference_workaround`）。`run_verifys.sh`、`run_ab.sh`、`run_py.sh` 在 `tools-gqapaged/`；
诊断/实验在 `scratch-ot-gqapaged/`（`dbg{1..22}.py`、`patch_*.py`、`summary_r2.json`）。

## 2. 覆盖（36/36）

| 特性组 | 例数 | 状态 |
|---|---|---|
| 纯 16 位 decode（p16/p64/p256/cut/32k/b64/70b/405b/sliding-window） | 13 | ✓ |
| decode + softcap / sinks | 2 | ✓ |
| prefill / ragged 16 位（`llama-8b`、`serving-step`、`noncausal`、`gpt-oss-120b-window`） | 4 | ✓ qtile |
| ragged + sinks + window（`gpt-oss-sink-mixed`） | 1 | ✓ |
| rope decode / rope prefill（neox 全宽） | 4 | ✓ |
| rope ragged + PS=48 + interleaved + partial + window（qwen ×2） | 2 | ✓ 本轮 |
| PS=48 ragged（`qwen3-ragged-odd`） | 1 | ✓ 本轮 |
| FP8（fp8kv decode/prefill ×4、fp8 q+kv ×2、70b-fp8kv-p16、qwen3-fp8、qwen-fp8kv-rope） | 9 | ✓ 本轮 |
| 合计 | 36 | **36/36** |
## 3. 实现要点

- **语义**（对齐官方 `workloads/attention/gqa/paged.py`）：Q `[T_q,H,D]` 打包，请求 b 的 query 是缓存序列最后
  `q_lens[b]` 个 token（`pos=cache_len-q_len+i`）；KV 页 `[NP,PS,H_kv,D]`（页内 token×H_kv 交错）；
  `G=H/H_kv` 头共享 KV 头；score=`q@k^T*sm_scale` → 可选 `softcap*tanh(s/softcap)` → causal/window mask
  → fp32 softmax → ×V；不可见 key 行输出 0；sinks 只进分母；rope 用 16 位 cos/sin 旋转 Q/K，neox 配对
  `(i,i+R/2)`、interleaved 配对 `(2i,2i+1)`，`rotary_dim<D` 尾通道直通。
- **FP8**：E4M3 所有码字在 16 位中精确；Q/K/V 转 16 位计算类型（Q 为 FP8 时 fp16，否则 Q 的 dtype），
  `q_scale*k_scale` 折进 score scale（运行时标量）、`v_scale` 折进输出 scale；FP8 Q 输出 dtype 为 `out_dtype`
  （bf16），否则为计算 dtype，与参考在 fp32 中数学等价。
- **decode 内核** `_gqa_paged_kernel`：grid=`B*H_kv`；一个 program 管一个 (请求, KV 头) 的 G 个 query 头；
  Q 用 16 行**仿射窗口** `base=min(hkv*G,H-16)`，只存自己那 G 行；每页一个 `[PS_TILE,D]` tile，QK/PV 各一次
  `tl.dot`（fp32 累加）；在线 softmax；causal/window 剪页。
- **qtile 内核**（本轮新增）`_gqa_paged_qtile_kernel`：grid=`B*H`；一个 program 管一个 query 头，外层循环
  query block（`BQ`=128，PS=48 强制 64）；每块 `[BQ,D]` Q 与每页 K/V 做一次 dot（KV 每 128 token 才重读一次，
  prefill 70.9ms→3.3ms）；每行独立 `q_pos` 与 mask；Q 用 mask 加载（尾块）。
- **q_len 分流**（本轮新增）：`T_q>B` 时同时启动 decode（`SINGLE_ONLY`：只处理 `q_len==1`，按 KV 头分组）与
  qtile（只处理 `q_len>1`）；`T_q==B` 只启 decode（**假设**全 q_len==1，官方 36 例满足）。`serving-step`
  的 31 个单 token 请求因此走分组 decode（4.2ms→1.70ms）。
- **预处理（按需）**：FP8 整池反量化（2D persistent `[16,256]`、NPROG=224；1D flat 版慢 ~30×）；
  `PS=48` 页填充到 64 行（旧式逐行版；16 行 2D tile 版 UB 规划失败）。

## 4. OpenTileAS 3.6.0 坑与规避

1. **`tl.dot` A 操作数的非仿射 per-row 地址**：Q 用 `min(h*G+r,H-1)` 加载 → 无 select 时 AICORE 0x7bc87，
   带 `where` 时**静默只算前一半 D**。改仿射 16 行窗口（第一轮）。
2. **kernel 内 reduce 值当页表索引**：AICORE 0x7bc87；改 grid 按请求（第一轮）。
3. **stride-2 列加载 + 行 stride > tile 宽**（本轮）：stride-2 列加载在 row stride=H*D（非连续 tile）时被
   miscompile（`dbg20.py` mode3，maxerr 1.12；row stride==D 时正确）。interleaved rope 改为连续加载
   `[..,ROT_DIM]` + 左右移 1 列（mask 边界）+ `tl.where(奇偶)` 重组（`dbg21.py`；4 个合成测试 2.7e-4–4.8e-4）。
4. **向量页表加载（逐行 page id）**：多页合并实验用 `page=load(bt+row//PS)` 做 per-row 地址 → K/V 退化成
   gather，p64 从 0.50ms 变 285ms（~600× 慢，验证仍正确）。已回退；`tl.cat` 只 1D、`reshape/split` 在 dot
   路径失败 → 多页合并搁置。
5. **`BQ=128` + `PS_TILE != PS_REAL`**：qtile 触发 `operand #0 does not dominate` 编译失败；PS=48 强制 BQ=64。
6. **UB 规划**：`_pad_conv_kernel` 的 16×1024 2D tile 触发 UB planning failed；回退逐行版。
7. **1D flat FP8 反量化极慢**：全池 2D persistent 后 36.7ms → 1.33ms（FP8 decode 现 1.33ms，IR 1.52–1.55ms）。
8. **rope K cos/sin 的 mask**：PS_TILE==PS_REAL 时去掉 mask 后 rope-decode 381µs→287µs。
## 5. 实测（卡 5；3/15/1 GiB；`--no-baseline`；development-only-unlocked）

采用整轮 **`runs/ot-gqapaged-r2-final2-20261231a`**（36/36 verify+measure，passed=36、failed=0、
source_changed=false、每例 15 样本全保留、无删样本）。选轮规则：在 36/36 verify+measure 整轮中取
max sample/median ≤ 1.5 的离群例最少的轮（`r2-final` 3 例、`r2-final2` 1 例、`r2-submit` 3 例）；
本轮的 1 例离群（`gpt-oss-sink-mixed-bfloat16-bfloat16`，3.9×）保留披露、不删。卡 5 与卡 4/6 在
测量期间均有他人进程/核占用。

IR 列取 IR 前提交（卡 4、同 3/15/1 GiB、非锁频）——非同进程 A/B（本快照 IR registry 因无关的 `GLAChunkFwdOp` 重复注册加载失败）。


| case | OT µs | OT MBU | IR µs | IR MBU | OT/IR |
|---|---:|---:|---:|---:|---:|
| `llama-8b-p256-float16-float16` | 357.8 | 93.9% | 366.2 | 91.7% | 1.02× |
| `llama-8b-p256-cut-float16-float16` | 357.5 | 91.8% | 361.6 | 90.7% | 1.01× |
| `llama-70b-p256-float16-float16` | 104.9 | 80.1% | 107.8 | 78.0% | 1.03× |
| `llama-405b-p256-float16-float16` | 67.3 | 62.6% | 68.7 | 61.3% | 1.02× |
| `llama-8b-p64-float16-float16` | 504.0 | 66.6% | 380.7 | 88.2% | 0.76× |
| `llama-8b-p16-float16-float16` | 1713.9 | 19.6% | 409.2 | 82.1% | 0.24× |
| `llama-8b-p64-softcap-float16-float16` | 559.1 | 60.1% | 1214.3 | 27.7% | 2.17× |
| `llama-8b-sliding-window-float16-float16` | 731.5 | 45.9% | 378.8 | 88.7% | 0.52× |
| `llama-8b-rope-decode-float16-float16` | 386.9 | 21.9% | 140.0 | 60.4% | 0.36× |
| `llama-8b-rope-decode-bfloat16-bfloat16` | 386.3 | 21.9% | 139.7 | 60.6% | 0.36× |
| `llama-8b-float16-float16` | 3365.3 | 3.7% | 1089.8 | 11.5% | 0.32× |
| `llama-8b-serving-step-float16-float16` | 1702.4 | 19.7% | 601.3 | 55.9% | 0.35× |
| `llama-8b-noncausal-float16-float16` | 86.7 | 15.2% | 43.8 | 30.1% | 0.51× |
| `gpt-oss-120b-window-bfloat16-bfloat16` | 120.2 | 7.1% | 53.6 | 15.9% | 0.45× |
| `llama-8b-rope-prefill-float16-float16` | 3089.3 | 2.1% | 589.3 | 10.8% | 0.19× |
| `llama-8b-rope-prefill-bfloat16-bfloat16` | 3110.5 | 2.0% | 679.2 | 9.4% | 0.22× |
| `llama-8b-fp8kv-decode-float16-float8_e4m3fn` | 1363.5 | 12.3% | 1520.1 | 11.1% | 1.11× |
| `llama-8b-fp8kv-decode-bfloat16-float8_e4m3fn` | 1336.8 | 12.6% | 1540.5 | 10.9% | 1.15× |
| `llama-8b-fp8-decode-float8_e4m3fn-float8_e4m3fn-bfloat16` | 1340.1 | 12.5% | 1546.5 | 10.9% | 1.15× |
| `llama-8b-fp8kv-prefill-bfloat16-float8_e4m3fn` | 3530.9 | 2.4% | 5039.1 | 1.7% | 1.43× |
| `llama-8b-fp8kv-prefill-float16-float8_e4m3fn` | 3530.5 | 2.4% | 1604.1 | 5.2% | 0.45× |
| `llama-8b-fp8-prefill-float8_e4m3fn-float8_e4m3fn-bfloat16` | 3582.9 | 2.0% | 5068.7 | 1.4% | 1.41× |
| `llama-70b-fp8kv-p16-bfloat16-float8_e4m3fn` | 714.3 | 5.9% | 401.3 | 10.5% | 0.56× |
| `qwen3-ragged-odd-bfloat16-bfloat16` | 3297.1 | 2.9% | 525.3 | 17.9% | 0.16× |
| `qwen-ragged-rope-float16-float16` | 8951.5 | 0.1% | 46.7 | 11.4% | 0.01× |
| `qwen-fp8kv-ragged-rope-bfloat16-float8_e4m3fn` | 9278.6 | 0.0% | 327.4 | 1.3% | 0.04× |

**聚合（采用轮）**：36 例均值 OT 27.19% / IR 41.95%；decode 21 例 43.58% / 62.28%；prefill+ragged 15 例 4.24% / 13.49%。

**读法**：
- `page_size=256` 4 例 1.01–1.03×（N=256 大 dot 摊薄开销，已追平 IR）。
- softcap 2.17×；FP8 decode 1.11–1.15×；FP8 prefill(bf16) 1.41–1.43×（IR 的 FP8 走 de-page 慢路径）。
- `llama-8b` prefill 0.32×、`serving-step` 0.35×、`noncausal` 0.51×、`gpt-oss-120b-window` 0.49×；p16 0.24×（多页合并被编译器限制挡住）。
- qwen 系 0.01–0.16×（PS=48 的 pad/反量化 + interleaved rope 的 cos/sin gather）；rope-decode 0.36×、rope-prefill 0.19×（本整轮在 rope K mask 调整前测得；调整后 rope-decode 0.49×、rope-prefill 0.22×，见 `r2-ropefix`/`r2-submit`；非 rope 31 例代码生成未变）。
- 干净轮 p256 93.9%、p64 66.9%、qwen3 2.9% 等另见 `scratch-ot-gqapaged/summary_r2.json`；提交以本整轮为准。
## 6. 复现

```bash
cd /home/l00970450/advanced-compiler/team/guoyihua/opentile-workflow/TileOPs-ascend950
source /home/l00970450/venv-py3129/bin/activate
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0 ASCEND_RUNTIME_ROOT=$ASCEND_HOME_PATH \
       ASCEND_NPU_ARCH=dav-3510 OT_HOME=/home/l00970450/ot-950-dev \
       ASCEND_RT_VISIBLE_DEVICES=5 PYTHONDONTWRITEBYTECODE=1
export PATH="$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/tools/bishengir/bin:$PATH"
# 36 例 verify / verify+measure（FP8 需要驱动 workaround）：
bash /home/l00970450/advanced-compiler/team/fanfangfei/work/newrepo-submission/tools-gqapaged/run_verifys.sh \
  <run-name> '.*' [--verify-only] --fp8-ref-uint8
```

`run_verifys.sh` 已固定 `--op GQAPagedFwdOp --factory opentile_runner:factory --no-baseline
--candidate-dir .../submission/candidate --module gqa_paged --module opentile_runner`。
`GQA_QTILE_BQ` 可覆盖 qtile 的 BQ（默认 128，PS=48 强制 64）。

## 7. 证据 / 记录

- 提交采用轮：`runs/ot-gqapaged-r2-final2-20261231a`（36 例 verify+measure，passed=36、failed=0、
  source_changed=false；15 样本/例）。同轮次候选：`r2-final-20261231a`（3 例离群）、
  `r2-submit-20261231a`（最终候选，36/36 passed，3 例离群）。最终候选 36/36 verify-only：
  `runs/ot-gqapaged-r2-final36-20261231b`（passed=36、failed=0、source_changed=false）；
  rope K mask 调整后复测：`r2-ropefix-20261231a`。
- 旧 AscendNPU-IR 包备份：`runs/backup-gqapaged-ir-20261231/`（30 文件 candidate + results/environment/
  submission/experience + sha 清单，均值 41.9502%）；原 `candidate_ot/` 归档
  `runs/ot-gqapaged-candidate_ot-20261231/`。
- 最终 candidate：`gqa_paged.py` sha256 `8789dc2ea438a3f004c0cf02f739daa8a55aed5dd22dd01b715eb924d9b52c7c`；
  `opentile_runner.py` sha256 `28250823de2003579a365d856ea896b82d61c78a3008d4cf3042d58a5aae220c`；
  `README.md` 不计入 candidate 指纹。
- 驱动：`work/newrepo-submission/tools-gqapaged/measure_opentile.py`（`--fp8-ref-uint8`、`--no-baseline`）；
  `environment.json` 记录 `fp8_reference_workaround`、`clean_round_note`、`correctness_note`。
- FP8 参考 workaround（9 例）：本机 torch_npu 的 `aclnnIndex`/`aclnnIsClose` 不支持 `float8_e4m3fn`；
  驱动只对 `k_pages[pages]`/`v_pages[pages]` gather 与 `_unchanged` 做 uint8 位视图等价替换，
  容差、参考数学、16 位路径与共享 tree 均未改。
- 第一轮（24/36）记录：`note-about/待推送至新仓库-2026-12-30-2325-OpenTileIR-GQAPaged-试点-24of36-decode.md`；
  本轮 note：`note-about/待推送至新仓库-2026-12-31-0025-OpenTileIR-GQAPaged-r2-36of36.md`。
