# 整算子实验与消融

适用于已有实现、已有整算子测量器的 `optimize` 任务。默认不开启。普通 Stage 4 的单核分析、精度、交错 A/B、合并复验和交付权限保持原样。这里增加的检查只决定是否需要保留基线或补测，不能签发正式验收。

## 版本和实验组

在本 Fork 中，`e0eb38e` 是 team 起点，`f9effb2` 只带入上一版分支预测与复盘。比较旧、新整套流程时可按提交检出。测单项贡献时统一使用新分支同一提交，固定平台、工具链、模型版本、采样参数、初始源码、输入和提案预算，关闭跨组经验读写。不要把其他开发分支的实验历史一并带入。

| 开关 | 开启时对 Agent 的影响 |
|---|---|
| priority | 先试每卡秒预期能提高平均 MBU 或 MFU 更多的候选。未影响的用例也计入分母，负收益参与排序 |
| routes | 比较实际与期望执行路径，检查短输入、负载偏斜和融合回退。最终回执需命中声明路径 |
| npu | 检查尾批分核、片上驻留和跨块重叠机会。估算超容量的候选先退出本轮排期 |

对照组 control 关闭三项，仍有相同的整算子保护。算子共享实现时分别检查，不能相互抵消。按原约定，跨算子分派、wrapper 和 IR 改动先交设计或集成流程处理，不能在本阶段直接改写。

## 准备

从完整验收清单提取算子和用例，包括共用代码的其他算子。按项目指定访存型用 mbu、计算型用 mfu。在看见候选实测前冻结 spec.json。下例数值只说明格式，5% 是示例的单例耗时回退上限，可按测量波动预先调整。它与项目的平均达标线独立。

```json
{
  "model": "fixed-model-revision",
  "budget": 1,
  "max_slowdown_pct": 5,
  "operators": {
    "Op": {"metric": "mbu", "cases": ["short", "long"]},
    "Peer": {"metric": "mfu", "cases": ["shared"]}
  },
  "ideas": [
    {"id": "balance", "cost": 10, "cases": [
      {"op": "Op", "case_id": "long", "saved_us": 12, "signals": {"tasks": 36, "cores": 28, "skewed": true}},
      {"op": "Peer", "case_id": "shared", "saved_us": -0.2}
    ]},
    {"id": "direct", "cost": 8, "cases": [
      {"op": "Op", "case_id": "short", "saved_us": 1, "path": "direct", "signals": {"single_token": true}}
    ]}
  ]
}
```

`cost` 是预计卡秒，`saved_us` 是整例预计节省的设备忙碌时间。可用 `resident_bytes` 和 `capacity_bytes` 描述同一存储层的峰值需求与上限，用 `independent_tiles` 表示可重叠的矩阵与向量阶段。只填平台与当前实现有依据的信号。排序按各算子预测百分点之和除以卡秒，单例贡献为原分数乘节省时间、除以新耗时和本算子总例数。预测不参与最终判定。

## 测量和执行

在 tilelang-mlir-ascend-950 目录运行。整算子测量器使用独立开发目录，从实际调用的源文件采样，不改计分器、主机权限、设备选择和正式计时协议。已有单核 runner 不生成整算子证据。缺此测量器时只能回放历史数据。

- 基线目录和候选目录分别提供 `environment.json` 和 `results.jsonl`。环境含 device、protocol、metric（mean_device_busy_union_ms）、repeats、相应的 mbu_peak 或 mfu_peak、script_sha256、source_sha256 和完整 selected（每项 [算子,用例]）。一并记录驱动、编译器、各库版本及预热和缓存协议。两侧环境除源码和实验绑定字段外严格相同。
- 可信测量器对实际调用的 Python 函数使用 `from operator_trial import measured_artifact`，导入路径为 `.agents/tools`。基线执行 `meta.update(measured_artifact(kernel))`。候选执行 `meta.update(measured_artifact(kernel, plan_file, selected_ids))`，填最终实际采用的候选 ID，完整保留基线时传空列表。记录整个实现的 source_sha256 和被测核文件的 artifact_sha256，不能给旧结果事后补签。
- 每例一行，含 op、case_id、params、seed、active_experts（适用时）、declared_bytes、flops、status=measured、backend、correctness（checked_outputs、total_outputs、unchecked_reason）、samples_ms、逐窗口 records[].latency_ms、latency_ms 均值和 mbu_pct 或 mfu_pct。重叠的设备区间只计一次。未知路径可由 warmup_launches[].function 补证。所有源记录留在受控测量目录。
- 以下命令生成八个实验目录。每组分别放入同一份 Op.py，使用隔离状态和缓存。只给本组 Agent 发送 scheduled 对应的提案和已开启的检查，关闭的信号及其他组结果不进提示词。记录尝试次数、失败、采样与消耗卡时。模型身份和实际调用预算仍需调度端核对。

```bash
python .agents/tools/operator_trial.py matrix spec.json baseline experiments
task=experiments/priority-routes-npu
python .agents/tools/statectl.py init --dir "$task" --project study --op Op --scenario optimize --hardware ascend-950pr-9579 --toolchain ascend --operator-trial baseline
python .agents/tools/statectl.py start 4 --dir "$task"
# 执行原有 Stage 4 和整算子复验。候选回执写入下方 candidate 目录。
evidence="$task/perf_opt/profiles/operator"
python .agents/tools/operator_trial.py replay "$evidence/plan.json" "$evidence/candidate"
python .agents/tools/statectl.py gate 4 --dir "$task"
python .agents/tools/statectl.py complete 4 --dir "$task"
```

只生成一组时使用 `python .agents/tools/operator_trial.py prepare spec.json baseline "$task/perf_opt/profiles/operator/plan.json" --features routes npu`。计划拒绝覆盖。init 从基线原件重算计划，gate 和 complete 复核计划、实际核文件及回执。任一算子均值降低、平均设备耗时增加或单例超出预定上限均暂停，交替复测后保留证据。小幅负差只表示需重测。不能用多轮单例最优拼接。用同一版源码测完整清单，报告对照差值和留出算子回退，至少配对比较只差一个开关的两组。

## 离线复查

从 Fork 根目录运行 `python scripts/verification/replay_optimizer.py`。仓库自带 Conv2d 的 31 例 Event 历史参考，仅检查逐例回退逻辑。附加 `--moe-data <本地归档的data目录>` 可重放 23 组 MoE 开发期全量对照，使用每轮保存的 ref，部分基线被不同轮次复用。两种计时协议分开报告。回放命令不启动设备，不修改任务，也不产生 Agent 自主优化收益结论。
