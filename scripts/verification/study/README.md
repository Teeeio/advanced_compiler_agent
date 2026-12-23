# 在空闲 910B2C 上筛选候选实现

## RMSNorm 单项优化与策略复用

在同一审核目标中依次登记 [rms_writeback](rms_writeback.py) 和 [rms_transfer](rms_transfer.py)，不设置 `repeat`。四个来源任务先排队，两个迁移任务等待策略。这六例都沿用原交付清单，单独要求计时后第三种子检查。设备协议复用既有的 `repeat` 校验开关，台账按首次试验记录。

1. 沿用 8 行一组、512 列 FP32 平方和归约，只把归一化和回写分块从 512 增到 4096 列。基线为上一轮入选的 `tl_rms_512`。对 2048×4096 和 2048×8192 按 FP16、BF16 分别验证，权重、参考和容差不变。
2. 同精度两个形状都要通过 75 初筛、193 六对全胜、389 计时后复核。发布器从两例证据提取改动、范围和实测降幅，两条用例索引指向同一组证据。反例只保留测量，缺少校验不发布。复测相悖可撤回原策略。
3. 后续轮询重新校验 PR 和生效证据。仅当上次持久化快照的对应策略仍然有效，才将同版本同精度的 2048×16384 任务从 blocked 转为 queued，保存 `guided_by`。迁移任务只测原先审核的实现，不执行经验文本。留出结果独立入账，不反向参与原策略提炼。精确查询按来源用例读取，未对其他设备开放。
4. 计费容器按[领取步骤](../README.md#分配空闲卡)逐批运行，先确认来源结果入账再签发留出任务。自动发布仅限当前 910B2C 研究库。行为规则、生产内核和正式验收仍需独立评审。

[六算子 D/B/A 对照](db/README.md)用原形状的逐轮硬件反馈调整提名，再用独立输入检验候选保护策略。

[六算子 B/C 对照](bc/README.md)使用修复后的候选选择器，比较增加已发布经验前后的入选率和完整耗时。

[六算子 A/C 对照](ac/README.md)比较起点硬件诊断对候选选择的影响，使用独立的研究任务和留出形状。

[设备回执与逐例样本](../../../reports/verification/910b2c-study/README.md)按 PR 区分历史批次。当前任务分组、执行器锁定和单批领取方式见[复验服务](../README.md)。

## 复测相同实现

维护者可在审核过的目标中附加 `repeat`，按模块列出本次复测的完整用例名。模块名必须与 `modules` 一致。保留原执行器和目标，使用新的 PR 和提交。以下示例只选择 Add 的两个广播用例。

```python
from study import control
repeat = {"add": ["linear-bias-fp16", "linear-bias-fp32"]}
target = dict(pr=pr, head=head, modules=list(repeat), repeat=repeat, hashes=control.hashes(repeat))
plan = control.plan(target, author, now)
```

先与上次快照逐项核对算子、工作负载、源码及依赖、调用次数。首批复测取上一轮全部 50 个纯 TileLang 和 55 个混合用例，包含上次保留基线的用例。维持种子 75 初筛和 193 复验的原始算法，计时结束后用种子 389 重新造数。基线和入选候选各用一份独立的设备输入，复用已经预热的实现，按原判据检查输出和输入是否被改写。第三组不参与选型或计时。仅对能生成该种子参考值的模块启用。设备端还核对实际载入的执行器文件摘要，将其写入复测回执。缺少通过记录、种子或摘要不符都不发布。

复测只新增测量。原策略的任一同模块、同用例、同源码复测失败或选型不一致时，整组策略暂停推荐。历史回执不改写。普通成员的单用例申请继续走原有通道。重复两次选型相同无法证明其他设备或其他输入也会受益。

按原流程生成批次报告后，用相同快照生成跨轮对照。运行环境、种子控制与事件计时可参阅 [PyTorch 2.10 可复现性说明](https://docs.pytorch.org/docs/2.10/notes/randomness.html)和 [torch_npu Event](https://github.com/Ascend/pytorch/blob/master/torch_npu/npu/streams.py)。

```bash
python study/repeat_report.py --snapshot "$SNAPSHOT" --pr "$PR" --output "$OUT"
```

## 同卡 FLA 参考与双精度 FFT

GLA 和 DeltaNet 的参考实现依赖 FLA。按 [FLA 0.5.2 的 Ascend 安装说明](https://github.com/fla-org/flash-linear-attention/blob/v0.5.2/INSTALL.md#ascend-npu)准备独立环境。本轮在同一张 910B2C 上使用 CANN 9.0.0、PyTorch 和 torch_npu 2.7.1、triton-ascend 3.2.1、fla-core 0.5.2。主环境仍为 PyTorch 和 torch_npu 2.10.0、TileLang 0.1.4。先核对设备空闲和可用空间，再逐项执行。下列命令从 `scripts/verification` 运行，两个解释器和私有输出目录用绝对路径指定。

```bash
python3 study/device_diagnostics.py fft "$OUT/fft.csv"
PYTHONPATH= "$FLA_PYTHON" study/device_diagnostics.py smoke "$OUT/smoke.csv"
PYTHONPATH= "$FLA_PYTHON" study/device_diagnostics.py fla "$OUT/fla.csv"
# 仅当首轮的 16 条编译错误与本批完全相同时运行以下补测
PYTHONPATH= "$FLA_PYTHON" study/device_diagnostics.py zero "$OUT/zero.csv"
python3 study/diagnostics_report.py "$OUT/fft.csv" "$OUT/fla.csv" "$OUT/zero.csv"
```

1. FFT 的两个 complex128 规格各测两种实现、两个种子。FLA 冒烟仅查四个输入。完整 FLA 诊断覆盖 GLA 12 例、DeltaNet 18 例，分别用种子 75 和 193 比较设备输出、FP32 末态与 CPU 递推。每次指定新路径。诊断不计时，不生成测量事实或策略。
2. 首轮 DeltaNet 的 8 个无初态预填充用例在两个种子下均报 `MLIRCompilationError`。FLA 的 [chunk_delta_h](https://github.com/fla-org/flash-linear-attention/blob/v0.5.2/fla/ops/common/chunk_delta_h.py) 在无初态时用 FP32 零矩阵初始化。补测仅在调用 FLA 时显式传入等形的全零初态，保留两份回执。此举验证数值，原先的空初态分支仍编译失败。初测没有这组错误时，跳过补测并省略汇总命令的最后一个参数。
3. 匹配的 FLA 输入、输出和末态保存在对应 CSV 旁的 `fla.tensors/` 和 `zero.tensors/`。复验端按算子、用例和种子校验索引摘要，再校验张量文件摘要。私有张量不入仓。重新生成的张量即使数值相同也可能具有不同摘要，须另行审查索引与版本。
4. 在主环境设置 `export FLA_REFERENCE_CSV="$OUT/fla.csv:$OUT/zero.csv"`，按正常流程分别领取 `gla_verified` 与 `delta_verified`。两版均读取原始输入，以 FLA 两项输出为参考。初态缺省的输入仍为 `None`，设备偏移和主机偏移保留原位置。采样只覆盖两种框架实现，不测 FLA。

## 后续批次

第三个扩展批次指定 `modules` 为 `["rms_tile","minp_tile","state_passing","coupling"]`，共 22 项。只发布实测记录，未经跨用例筛选不发布方法。

- RMSNorm 的 5 个预填充用例对比 256 和 512 列的 TileLang 平方和归约。框架在 NPU 上完成倒平方根与加权。该对照不能用于判定是否快于原生融合实现。
- MinP 的 8 例用 TileLang 计算行最大值或分段最大值，计入合并、阈值和掩码写入，与框架 masked_fill 对照。两项均沿用首批输入、CPU 参考和容差。
- SSDStatePassing 验证各块输入状态和末态，对照逐块计算与预计算衰减。SSDChunkCoupling 核对分组矩阵乘和下三角截取。两项为框架对照。

第二个扩展批次指定 `modules` 为 `["amax_tile","topp_tile","gemm","conv_update","recurrent","topktopp","mhc_post","postpermute"]`，共 60 项。

- Amax 比较两个 TileLang 分块。TopP 只把 16 路顺序累加放入 TileLang，排序和阈值仍由框架完成。两类均事先按模块、精度和提交号分组，只有至少两个不同用例且全组一致胜出，才发布用于相应已测用例的方法。
- GEMM 比较两种权重布局并计入必要的转置。ConvUpdate、SSDRecurrent 返回结果和新状态，验证一次状态更新的数值，不证明原地写入契约。TopKTopP 按清单固定的 k 列表先筛选再归一化。MHCPost 对比批量外积和广播。MoEPostPermute 按七个唯一 ID 验证反向索引。
- 上卡前运行 `python -B -m unittest study.test_amax_tile study.test_topp_tile study.test_gemm study.test_recurrent_conv study.test_topktopp study.test_mhc_post study.test_postpermute study.test_sweep`。CPU 测试的 DSL 模拟只验证索引和运算。

在原协议下指定 `modules` 为 `["topp_stable","ssd","hadamard","topk","merge","add_guided","add_channel"]`，共 44 个任务。升级时确认没有排队或在途任务，将旧执行器按其 SHA-256 保存至 `versions/<摘要>.py`。保留旧任务配置中的摘要，只在新任务中绑定已审查的新版 `experiment.py`。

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
