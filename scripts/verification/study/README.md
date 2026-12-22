# 在空闲 910B2C 上筛选候选实现

## 后续批次

第三个扩展批次指定 `modules` 为 `["rms_tile","minp_tile","state_passing","coupling"]`，共 22 项。只发布实测记录，未经跨用例筛选不发布方法。

- RMSNorm 的 5 个预填充用例对比 256 和 512 列的 TileLang 平方和归约。框架在 NPU 上完成倒平方根与加权。该对照不能用于判定是否快于原生融合实现。
- MinP 的 8 例用 TileLang 计算行最大值或分段最大值，计入合并、阈值和掩码写入，与框架 masked_fill 对照。两项均沿用首批输入、CPU 参考和容差。
- SSDStatePassing 验证各块输入状态和末态，对照逐块计算与预计算衰减。SSDChunkCoupling 核对分组矩阵乘和下三角截取。两项为框架对照。

第二个扩展批次指定 `modules` 为 `["amax_tile","topp_tile","gemm","conv_update","recurrent","topktopp","mhc_post","postpermute"]`，共 60 项。

- Amax 比较两个 TileLang 分块。TopP 只把 16 路顺序累加放入 TileLang，排序和阈值仍由框架完成。两类均事先按模块、精度和提交号分组，只有至少两个不同用例且全组一致胜出，才发布用于相应已测用例的方法。
- GEMM 比较两种权重布局并计入必要的转置。ConvUpdate、SSDRecurrent 返回结果和新状态，验证一次状态更新的数值，不证明原地写入契约。TopKTopP 按清单固定的 k 列表先筛选再归一化。MHCPost 对比批量外积和广播。MoEPostPermute 按七个唯一 ID 验证反向索引。
- 上卡前运行 `python -B -m unittest study.test_amax_tile study.test_topp_tile study.test_gemm study.test_recurrent_conv study.test_topktopp study.test_mhc_post study.test_postpermute study.test_sweep`。CPU 测试的 DSL 模拟只验证索引和运算。

在原协议下指定 `modules` 为 `["topp_stable","ssd","hadamard","topk","merge","add_guided","add_channel"]`，共 44 个任务。更新部署时先归档已有终态批次的配置，核对旧模块不变、无排队或在途任务，再独立审查新版 experiment.py，更新已部署配置中对应的运行器摘要。旧回执、任务 ID 和当时实际执行的源码版本不变。禁止在队列非空时更换运行器。

- TopP 严格沿用原始 CPU 参考和逐位比较。对照 [PyTorch 2.10 CPU softmax](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/cpu/SoftMaxKernel.cpp) 和 [SLEEF 单精度指数](https://github.com/shibatch/sleef/blob/master/src/libm/sleefsimdsp.c) 在设备上复现分道累加顺序。仅用于验证精度，代价是大量串行加法。
- SSDChunkCumsum 和 MergeAttentionStates 逐项检查两个输出。Merge 仅覆盖 Ascend 的自然对数规格。Hadamard 检查 20 阶基矩阵。TopK 只对比固定清单给定的 k 列表。四项均为独立框架对照。
- 等形 Add 只有同一设备、形状、精度的分块策略仍在发布时才入队。用已选的 4096 分块对照新候选 8192，记录 guided_by。该比较不能独立证明知识库带来的因果收益。通道广播 Add 另测半平面与整平面 TileLang 内核，原框架结果留档。
- SSD 的首个代表任务还采集实际 SDK 的模块导入及公开符号表。使用 `python study/toolchain.py 回执.json sdk.csv` 对照 75 个交付包。只读 AST，不执行原交付代码。缺符号是移植线索，符号存在不证明编译、执行或验收成功。

新增离线检查在 scripts/verification 下执行 `python -B -m unittest study.test_sweep study.test_ssd_hadamard study.test_topk_merge study.test_topp_stable study.test_audit_history`。历史记录见[缺值核对](../../../reports/verification/910b2c-study/history-audit.md)。

## 首批范围

这是受审查的有限候选搜索。程序不会执行 PR 中的命令或自动修改正式交付。可选实现由受信任的工具快照提供，所有数字来自执行时的回执。

| 算子 | 用例 | 方案 |
|---|---:|---|
| Add | 12 | 9 例 TileLang 以 2048 为基线，比较 1024、4096。3 例 CNN 广播对照直接广播与显式展开。 |
| Amax | 5 | 一次归约对比取最大值并返回索引，双轴用例另测分阶段归约。 |
| RMSNorm | 34 | 逐步 FP32 计算与原生融合对照，6 个超大形状均分四块并计入拼接开销。 |
| MinP | 8 | 按相同阈值对比 masked_fill 与 where。 |
| TopP | 9 | 在全词表排序后对比最小值与按位置提取阈值。用 CPU 独立计算同概率组的保留条件。 |

## 决策流程

1. 先核对单张 910B2C 空闲健康、软件版本和代码摘要。用种子 75 生成输入，对每个候选与 CPU 参考比对，并检查输入未被修改。每种实现预热三次。去掉错误候选，按正序、逆序、正序分别采样，取三次中位数最低的非基线实现。
2. 用种子 193 重新生成输入，再验证两种实现，按 ABBA 重复三轮。每版保留六个 NPU Event 样本。含至少 2²⁶ 个元素的用例及 TopP 每段调用一次，其他用例每段十次取平均。输入生成、传输、CPU 对照与编译均在计时区间外。
3. 候选须在筛选时中位数低于基线，且换种子后六对耗时都低于基线，才进入本次推荐。否则保留原基线。未测、错误或协议不一致均不得发布。耗时上升的正确观测仍保留。
4. 方法限定 910B2C、已测形状和相同精度。首批评估等形连续 Add 和预填充 RMSNorm，扩展批次另评估 Amax 分块和 TopP 混合实现。组内至少两个不同用例且全组采用同一候选才准入。一个失败、回退或不同选择都会否决整组。策略以适用用例展开供精确检索，按证据任务集合去重计数。检索会保留有效的历史策略，使用时同时核对最新用例和提交版本。
5. 独立进程对各算子指定的代表用例采集 [Ascend PyTorch Profiler](https://github.com/Ascend/pytorch/blob/master/docs/en/developer_notes/ascend_pytorch_profiler_user_guide.md) Level1。按基线和入选候选分别保留任务数、时长总和、最长任务及可读的流水线计数器。采集失败时只保留已有 Event 样本。总和不表示设备忙碌并集，不能推断正式 MFU、MBU 或因果收益。

## 运行和撤回

沿用[复验服务](../README.md)。在 Linux 控制端安装已审查的工具。维护者在私有状态目录写入 `study-target.json`，内容为 `{"pr": 7, "head": "<完整提交号>", "hashes": {}}` 形式，例中的编号需按实际替换。`hashes` 从核对过的提交用 `python3 -c 'from study.control import hashes; import json; print(json.dumps(hashes()))'` 生成，与控制端文件一致才能入队。扩展批次分别使用 `study-target-pr<编号>.json`，配置中加入上文的 `modules` 列表，将同一列表传给 `hashes(modules)` 以包含依赖。只接受[控制端允许的基线](control.py)和授权作者。不要将配置和任务券提交到仓库。

失败项的修正单独开 PR，在另一个 `study-target-recheck.json` 中指定新 PR、提交号和 `"modules": ["add_cast", "topp_fix"]`，使用 `hashes(["add_cast", "topp_fix"])` 固定依赖。该批只复验原先失败的 3 个 BF16 Add 和 9 个 TopP，不覆盖旧记录。Add 在 UB 内升至 FP32 相加并舍入回 BF16，仍要求与 CPU 的 BF16 结果严格一致。TopP 复用原始输入和 CPU 参考，对所有掩码和保留值逐位比较。

定时服务读取目标 PR 和本地摘要。更新 PR、撤回目标或关闭未合并 PR 会使旧事实退出检索。按量实例用 `pilot.py --prepare` 生成单批脚本。调优批次有效期 30 分钟，仅允许 HTTPS 领取和回传各一次。空闲检查通过后在独立目录运行 `timeout 1500 python3 -u worker.py`。确认回传后关闭按量实例。已登记的常驻 SSH 节点由调度器检查并派发。

从 scripts/verification 目录离线检查。需要 Python 3.11+、PyTorch、PyYAML 和 Node.js 18+。

```bash
python -B -m unittest test_pilot study.test_control study.test_add study.test_reduce study.test_sampling study.test_add_cast study.test_topp_fix
node --test ledger/test/api.test.cjs
```

这些试验不替代 950PR 原内核、同输入 GPU 比对、正式锁频和验收判定。
