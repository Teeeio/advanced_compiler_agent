# 在空闲 910B2C 上筛选候选实现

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
4. 方法限定 910B2C、已测形状和相同精度。只评估预先指定的两个范围，即等形连续 Add 和预填充 RMSNorm。组内至少两个不同用例且全组采用同一候选才准入。一个失败、回退或不同选择都会否决整组。策略以适用用例展开供精确检索，按证据任务集合去重计数。
5. 独立进程对各算子指定的代表用例采集 [Ascend PyTorch Profiler](https://github.com/Ascend/pytorch/blob/master/docs/en/developer_notes/ascend_pytorch_profiler_user_guide.md) Level1。按基线和入选候选分别保留任务数、时长总和、最长任务及可读的流水线计数器。采集失败时只保留已有 Event 样本。总和不表示设备忙碌并集，不能推断正式 MFU、MBU 或因果收益。

## 运行和撤回

沿用[复验服务](../README.md)。在 Linux 控制端安装已审查的工具。维护者在私有状态目录写入 `study-target.json`，内容为 `{"pr": 7, "head": "<完整提交号>", "hashes": {}}` 形式，例中的编号需按实际替换。`hashes` 从核对过的提交用 `python3 -c 'from study.control import hashes; import json; print(json.dumps(hashes()))'` 生成，与控制端文件一致才能入队。不要将配置和任务券提交到仓库。目标仓仅接受本 Fork 的 team、feat/verification-pilot 和 feat/idle-tuning-910 基线，受原授权名单约束。

失败项的修正单独开 PR，在另一个 `study-target-recheck.json` 中指定新 PR、提交号和 `"modules": ["add_cast", "topp_fix"]`，使用 `hashes(["add_cast", "topp_fix"])` 固定依赖。该批只复验原先失败的 3 个 BF16 Add 和 9 个 TopP，不覆盖旧记录。Add 在 UB 内升至 FP32 相加并舍入回 BF16，仍要求与 CPU 的 BF16 结果严格一致。TopP 复用原始输入和 CPU 参考，对所有掩码和保留值逐位比较。

定时服务读取目标 PR 和本地摘要。更新 PR、撤回目标或关闭未合并 PR 会使旧事实退出检索。按量实例用 `pilot.py --prepare` 生成单批脚本。调优批次有效期 30 分钟，仅允许 HTTPS 领取和回传各一次。空闲检查通过后在独立目录运行 `timeout 1500 python3 -u worker.py`。确认回传后关闭按量实例。已登记的常驻 SSH 节点由调度器检查并派发。

从 scripts/verification 目录离线检查。需要 Python 3.11+、PyTorch、PyYAML 和 Node.js 18+。

```bash
python -B -m unittest test_pilot study.test_control study.test_add study.test_reduce study.test_sampling study.test_add_cast study.test_topp_fix
node --test ledger/test/api.test.cjs
```

这些试验不替代 950PR 原内核、同输入 GPU 比对、正式锁频和验收判定。
