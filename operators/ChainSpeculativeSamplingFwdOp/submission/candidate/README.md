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

## 已知限制

`_chain_sum` 仍为每批 32 块并行求和，词表级带宽未吃满；`_chain_pick` 的 token 填充仍为小循环；小 batch 下 `_chain_verify` 固定启动开销占比较高。
