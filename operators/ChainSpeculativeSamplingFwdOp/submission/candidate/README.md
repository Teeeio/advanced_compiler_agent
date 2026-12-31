# ChainSpeculativeSamplingFwdOp OpenTileIR 迁移与正确性

路线：OpenTileIR（Triton + OpenTile 工具链）。算法：链式投机采样验证，输入 `draft_probs,draft_token_ids,target_probs,seed,offset`，输出 `output_token_ids,num_accepted`。

## 文件与入口

- `chain_sampling.py`：本算子入口 `chain_speculative_sampling(draft_probs, draft_token_ids, target_probs, seed, offset)` 及优化后的 Triton 内核 `_chain_u/_chain_verify/_chain_finish`（保留原 `_chain_uniform`、`_pick_u_prep`、`_pick_u` 供离线编译清单使用）；通过 `ops.py` 的 `ChainSpeculativeSamplingFwdOp`（staticmethod）适配层调用。
- 源码基于公开仓库 `xiaolv-667/opentile-seven` 提交 `8d0f1ed` 的 `chain_sampling.py`，并优化了主路径。

## 环境

Ascend950PR_9579；CANN 9.2.1；Python 3.12.16；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；Triton 3.6.0（OpenTile 后端）；本路线未安装 TileLang。`environment.json` 的 `source_sha256` 是执行源码快照全部 51 个已跟踪 `.py` 文件的规范化摘要，`artifact_sha256` 为本目录非 Markdown 源码指纹。

## 官方用例验证

用例 ID、参数来自团队仓 `scripts/stages/cases.json`，种子按 `scripts/stages/check.py` 的 `seed_for(op, case_id)` 生成（sha256 前 4 字节小端）；输入由参考 workloads 快照生成，使用官方 Verify 检查全部输出。

官方 7 例（`llama-8b-b16-n4`、`llama-8b-b64-n4`、`ds-v3-mtp-n1`、`ds-v3-mtp-n3`、`qwen3-235b-eagle-n5`、`llama-8b-b17-n8`、`llama2-7b-b256-n1`）全部 `verified`。官方校验使用 `Custom`（token 支持集与分布），记录中的 `max_abs_err`（31430～149203）是整数 token id 输出的逐元素绝对差，不是连续数值误差。

## 本轮优化（开发版）

- 原路径由 32 个 torch 小内核组成：`reshape/long` 转换、gather、mul/cmp、cumprod/sum、cat/zeros、`residual` 全词表物化、`_pick_u_prep`+`_pick_u` 的 1024 步标量循环以及输出 where/cast/contiguous。
- 现融合为 2 个 Triton 内核（内核数 32→2）：
  - `_chain_verify`：每批一次完成 uniform 公式、draft/target 概率读取、accept 前缀乘积与 `num_accepted` 统计，写出 `u_final`；
  - `_chain_finish`：直接按 `num_accepted` 行读取 target/draft 计算 `max(t-d,0)` 部分和（不再物化全词表 residual），用向量化 `tl.cumsum` 定位采样 token，并一次填出 `output_token_ids` 与 `num_accepted`（省去所有 cast/contiguous/gather/where 内核）。
- 开发环境 A/B（Ascend950PR_9579 / CANN 9.2.1 / Python 3.12.16，预热 3 次、采样 5 次、1 GiB 冲刷，**非仓库标准性能环境，未写入 `results.jsonl` 的 `measured` 行**）：7 例平均延迟 472.67→172.62µs（约 −63%），平均 MBU 3.024%→8.193%，内核数 32→2；官方 7 例仍全部通过。

## 第二轮优化（v2，标准环境 3/15）

- 原 `_chain_finish` 每批在单个 program 内串行循环 `NB=127` 个词表块，小 batch 时只占用少量 Vector 核。
- 拆为 `_chain_sum`（grid=`(batch, NB)`，每个 program 负责一个 1024 元素词表块，铺满 56 个 Vector 核）+ `_chain_pick`（每批读取 128 个部分和，向量化 `tl.cumsum` 定位词表块，再读目标块完成采样与输出填充）。
- 标准环境（CANN 9.2.0 / Python 3.12.9 / torch 2.13.0+cpu / torch_npu 2.13.0.rc1 / TileLang 0.1.15）官方 3/15 采集 7 例 measured：平均延迟 133.61µs（v1 官方 3/15 约 172.6µs），平均 MBU **10.781%**（目标 90%），7/7 Custom 校验通过；单例延迟 60.2~212.3µs。

## 第三轮优化（v4，两级 cumsum 选择）

- `_chain_pick` 原对选中的 1024 元素做一次 `tl.cumsum`；改为 8×128 两级：先用 `tl.reshape(p,(8,128))` 求 8 个分块和并对 8 元素做 `tl.cumsum` 定位命中分块，再只对命中 128 元素重新 load 并做小 cumsum，降低向量 scan 开销；无命中时回退到全块最后非零位置保持语义一致。
- 标准环境（CANN 9.2.0 / Python 3.12.9 / torch 2.13.0+cpu / torch_npu 2.13.0.rc1 / TileLang 0.1.15）官方 3/15 采集 7 例 measured：7/7 Custom 通过，平均延迟 105.58µs，平均 MBU **13.560%**（v2 10.781%，目标 90%）；单例 46.56~141.18µs。

## 第四轮优化（v5，词表分块放大到 4096）

- `_chain_sum` / `_chain_pick` 的词表分块从 1024 放大到 4096：每批部分和数量从 ~127 降到 ~32，减少 program 波次与部分和长度；`_chain_pick` 自动变为 32×128 两级 cumsum 选择。测试过 BLOCK=8192 略慢（76.30µs / 18.61%），回退到 4096。
- 标准环境（CANN 9.2.0 / Python 3.12.9 / torch 2.13.0+cpu / torch_npu 2.13.0.rc1 / TileLang 0.1.15）官方 3/15 实测：7/7 Custom 通过，平均延迟 **75.79µs**，平均 MBU **18.723%**（v4 13.560%，目标 90%）；单例 37.44~100.47µs。

## 第五轮优化（v6，纯 Triton 早停多候选拒绝采样）

- 在纯 OpenTile/Triton 路线内实现专家提出的残差拒绝采样：
  - `B>=32`：单核 `_chain_fused`（grid `(B,)`），inline `_chain_verify` + 按需扫描 target 行（固定 `for jb in range(NB)` + 运行时标量 `if` 控制是否真的发起块 load，规避 OpenTile 嵌套 `while`/loop-carried tile 的 CFG lowering 限制）+ K=16 候选拒绝采样（`u_m=_chain_u(b,N+2m)`、`r_m=_chain_u(b,N+2m+1)`；接受条件 `r_m*q < q-d`）+ 极小概率全拒时的残差回退；
  - `B<=17`：`_chain_tsum`（grid `(B,NB)` 只读 target 行，流量 1×declared）+ `_chain_select`（grid `(B,)` 多候选选择/回退），避免单核 grid=B 只有 16/17 个 program 的并行度不足；
  - 块和放全局小 scratch `BSum[B,SP]`，动态 CFG 中只携带标量（解决 `_chain_fused` 编译失败）。
- 标准环境（CANN 9.2.0 / Python 3.12.9 / torch 2.13.0+cpu / torch_npu 2.13.0.rc1 / TileLang 0.1.15）官方 3/15 采集 7 例 measured：7/7 Custom 通过，平均延迟 **59.94µs**，平均 MBU **23.627%**（v5 18.723%，目标 90%）；单例 35.81/78.63/74.35/68.71/46.13/37.08/78.88µs。

## 第六轮优化（v7，参考 84tests 经验的 verify 提前跳过）

- 参考 `_reject_sampler_kernel` 的 `if not rejected:` 写法：verify 循环中一旦 `alive==0`（已出现拒绝），用运行时标量 `if alive == 1:` 跳过后续 draft/target 概率读取与 PRNG 计算，结果语义不变；
- 标准环境官方 3/15 实测：7/7 Custom 通过，平均延迟 **59.01µs**，平均 MBU **24.010%**（v6 23.627%）；单例 35.73/75.73/73.94/67.51/44.86/37.05/78.26µs。
- 同时验证并回退了参考中其它方向（均无收益或编译失败）：向量化 verify + `tl.cumprod`（平均 66.25µs/21.59%，变慢）；向量 masked token 输出；固定 launch `num_warps=4/8, num_stages=3, multibuffer=True`（持平）；`BLOCK=2048`（变慢 75.09µs）；constexpr N/V/NB 特化（持平）；`CH=64`（持平）；`tl.extra.cann.extension.extract_slice`（OpenTile scan UB 对齐规划编译失败）。

## 第七轮优化（v8，小 batch chunk 和选择 + grid(B,G) tsum）

- 小 batch（`B<=17`）两内核路径：
  - `_chain_tsum` 改为 `grid(B,G)`（`G=max(1,min(NB,56//B))`），每个 program 只做一次 verify 再循环处理约 `ceil(NB/G)` 个块，b17 的重复 verify 开销大幅下降；
  - `_chain_tsum` 扫描时同时保存每 128 元素的 chunk 和（`ChunkPartials`）；
  - `_chain_select` 主选择改为 `_sel_token_c`：先查 chunk 和定位 128 子段，再只加载 512B 目标子段，不再每次重读 16KB 整块或做 4096 维 reshape/cumsum；
- 大 batch（`B>=32`）继续使用 v7 单核 `_chain_fused` 早停路径（实测 chunk 和存缓冲在该路径会拖慢扫描，未合入）；
- 标准环境官方 3/15 实测：7/7 Custom 通过，平均延迟 **57.81µs**，平均 MBU **24.590%**（v7 24.010%）；b16 32.29µs、b17 30.96µs（v7 分别 35.73/37.05µs）。
- 已知限制：OpenTile/Triton 的 L2 `NOTALLOC_KEEP` 仍未在候选内实现（需编译器后端补丁）；本轮仅在干净标准环境记录 candidate 纯优化成绩。

## 第八轮优化（v9，大 batch 扫描块 8192）

- 大 batch（`B>=32`）`_chain_fused` 路径按词表选择扫描块：`V>=65536` 用 `BLOCK=8192`，`V<=32768`（b256）用 `BLOCK=4096`，小 batch（`B<=17`）保持 `BLOCK=4096` 的 chunk+grid tsum 路径；
- 标准环境官方 3/15 实测：7/7 Custom 通过，平均延迟 **51.76µs**，平均 MBU **27.544%**（v8 24.590%）；单例 b16 32.09µs、b64 65.44µs、ds-n1 67.54µs、ds-n3 56.50µs、qwen 37.79µs、b17 31.10µs、b256 71.84µs；
- 同时验证并回退：全部 batch 走两内核（70.45µs/20.67%）、双向早停（OpenTileIR `ub.poison` 编译失败）、大 batch chunk 和（拖慢扫描）、BLOCK=1024/2048 小 batch（更慢）。

## 已知限制

距 90% 目标仍远：E1 已实锤写 flush 的 L2 dirty victim 把 OpenTile/Triton 流式读带宽砍半（676 vs 读 flush 1366 GB/s）；E2 显示 OpenTile 的 `eviction_policy`/`cache_modifier` 未落到 `NOTALLOC_KEEP`；E4 显示 TileLang `NOTALLOC_KEEP`+真双缓冲可达 1280 GB/s（但当前赛道约束保持纯 OpenTileIR）。后续需继续做双向按需早停、小 batch 铺满 56 核，并评估/修复 OpenTile 后端 L2 hint 与双缓冲支持。
