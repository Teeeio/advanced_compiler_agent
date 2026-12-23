# 分支预测与复盘

按 kernel、workload 和分支分别保存到 perf_opt/profiles 下。原有 perf_records.jsonl 字段和胜负规则不变。外部测量器可导入同一工具的 plan、review 执行以下步骤。

1. 从最佳版本的原始 profile 摘录数值和单位，结合代码中每块字节数、计算量、核分配、同步或依赖链，说明把时间花在哪里。流水线利用率可重叠，不能相加成耗时。没有计数器就标未知并列出可验证的代码推算。至少比较两个思路，写明为什么先试其中一个。
2. 试跑前写 decision.json。evidence 写测量值与代码推算，bottleneck 写主要瓶颈与尚存的疑点，change 写选定改动、被放弃的备选及排序依据，falsifier 写可推翻该判断的可观测变化，revision 首轮写初始假设，后续写上轮预测、实测偏差、证据和这次因此改变的选择。base_us 是当前目标内核耗时，expected_us 是预期耗时区间，给出估算依据。resources 按在用存储层列出 [峰值估算字节, 硬件上限字节]，包括并行缓冲和临时区，未知开销注明。超限先改方案。
3. 运行 `python .agents/tools/optimizer_feedback.py plan decision.json branch.py prediction.json`，保存源码摘要及预测。每次使用新的分支目录，禁止用实测改写预测。
4. 测量后写 result.json，含测量侧源码 sha256、status。成功用 ok 和同口径 base_us、actual_us，失败用 failed 和 error。执行 `python .agents/tools/optimizer_feedback.py review prediction.json result.json review.json`。用同期 base 校准预测区间，区分慢于、快于、落入预测和无效四种结果。按最新计数器核对 falsifier，在 opt_log.md 写明能支持或否定的因果假设及下一步。命中区间本身不证明归因正确，只有实测与精度门禁决定是否采用。
