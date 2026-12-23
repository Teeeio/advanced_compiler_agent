# 对照已发布经验能否提高六个算子的优化效果

[真机报告](../../../../reports/verification/910b2c-study/agent-bc/README.md) · [发布事实](../../../../reports/verification/910b2c-study/agent-bc/facts.json) · [设备回执](../../../../reports/verification/910b2c-study/agent-bc/result.json)

在同一张 Ascend 910B2C 上，加入经验后 B 相对 C 的等权耗时几何平均降低 0.92%，换输入和顺序后降低 0.80%。对起点六对全胜的留出形状从 10/12 变为 9/12。**本轮观察到少数形状提速，未提高主指标。** 两轮对 C 均六对全胜的是 MinP 128 行和 RMSNorm 3072 行。

## 先修复选型回退

原始 #32 记录中，TopP 16 行初筛第一名复核只胜 5 对，程序直接退回起点。现在 [pick](../ac/run.py) 按初筛中位数升序检查，跳过错误、缺样本和未全胜的候选，选首个快于起点且通过全部门槛的实现。只用 75、193、389 三组数据决定，最终输入不参与。这个修复作用于能获得全部候选复核数据的实验执行器，未改变正式验收或旧队列。

- 36 次旧选型重放只改变这一项，改选 w768。另用新输入实测 w768 从 1636.18 降至 1530.74 µs，降低 6.44%，六对全胜。这是旧反例的独立复测。新一轮 TopP 首选已合格，没有触发回退。
- 本轮 SSDChunkState 2048 的两组和 Amax 3072 的 B 组确实触发次选。前者次选在最终输入上六对全胜。后者换掉了 C 的 w256，新候选未入选，次选 editC 复测五胜一平（86.318 µs 对 86.318 µs），使主指标少 1 例。

## 经验如何改变提名

[检索脚本](retrieve.py)调用项目的 `kb_search.py --verified-file`，从第 29 批发布快照中精确匹配设备、算子、起点用例，保留回退记录。19 条测量含 6 条复测，2 条策略分别为 Add 已采用的分块和 RMSNorm 的框架对照。没有把重复测量当成新的方法，也没有把框架实现替换为参赛候选。

C 使用 [#32 的源码、计时、起点诊断及冻结提名](../../../../reports/verification/910b2c-study/agent-ac/inputs.json)，本轮全部重新执行。B 在隔离上下文中看到相同材料、C 的三项提名和检索到的已发布事实。没有提供 #32 结果或 12 个留出形状。每个算子最多替换一项，在上机前冻结。留出只针对提名阶段，仍按形状重新选型。[提名代码和依据](proposals.py)由本次提名 Agent 生成，[打包器](pack.py)验证引用并生成内核，设备端不读知识库原文。

| 算子 | C 被替换项 | B 的提名依据和改动 | 新提名入选 |
|---|---|---|---:|
| Add | flat2048 | 4096 优于 2048，展平到 8192 未稳定获益。用两行交错读写保留 4096 分块 | 1/3 |
| RMSNorm | w1024 | 512 列曾两次胜过 256，改用 512 归约与整行回写 | 3/3 |
| Amax | w256 | 256 列曾两次回退，改试 1024 列与向量同步 | 0/3 |
| MinP | split4 | 混合实现两次输给框架，改为每行六段、每子核八段、每块 1336 列 | 3/3 |
| TopP | w384 | 保留已验证的顺序累加，分八块并单独处理首块 | 3/3 |
| SSDChunkState | 无 | 已知融合衰减有效，缺少支持改变矩阵布局的证据 | 同提名 |

这些改动是依据历史事实提出的新假设。两组各有 3 个候选名额，B 额外做过一次基于检索的修改。未设置额外思考但不给经验的对照，未对齐模型 token 和独占机时。测得的是这次提名流程的净变化，无法单独归因于检索。未执行生产 Agent 自动更新、经验入库或 950PR 验收。

## 测量与复现

单卡 CANN 9.0.0、torch 和 torch_npu 2.10.0、TileLang 0.1.4、x86_64 AVX512。Add、RMSNorm、Amax 为纯 TileLang，其他三项包含框架操作。共 87 个形状和实现组合，通过 CPU 参考和输入检查。逐例墙钟合计 56.971 秒，包含编译及检查。相同实现共用观测，每个 NPU Event 样本为 10 次调用均值，TopP 为 1 次。预热 3 次，交错计时 ABBA 或 BAAB 三轮。复测均不改选。

1. 种子 887 测各组所选实现与起点。主指标为 12 个留出形状中复测六对严格快于起点的比例。两组选择不同时单独直测。相同实现计 1×，包含共同回退。另测变更槽位和 TopP 反例。
2. 对 11 个异选用例，种子 991 交换先后顺序再直测。原始数组 direct、confirm、edit_direct 均按 B、C 排列。对照表统一展示 C → B。非全胜保留实测比值，胜负记未定。第二轮复用同选 1×，未重新测起点或重新提名。
3. MinP 的框架对照另行计时。128 行时 B 比 C 少用约 8% 的时间，但仍比框架慢约 2.26%。三个形状均未超过框架。

仓库根目录下可以离线重建候选和报告。需要复核检索时，在有原始受信任快照的环境运行 `python scripts/verification/study/bc/retrieve.py SNAPSHOT.json fresh-facts.json`。打包仅使用已审核源码和归档的发布事实。重打包的 ZIP 时间戳可改变文件摘要。

```bash
dir=reports/verification/910b2c-study/agent-bc
python -B -X utf8 -m unittest scripts.verification.study.ac.test_ac scripts.verification.study.bc.test_bc -v
python -B -X utf8 scripts/verification/study/bc/report.py "$dir/result.json" /tmp/bc-report
python -B -X utf8 scripts/verification/study/bc/pack.py "$dir/facts.json" bc.pyz
```

仅在已授权空闲 910B2C 单卡环境运行 `python -u bc.pyz fresh-result.json`，已有同包同环境输出会续跑。实测归档 38 个成员均经逐字节核对。设备与本地回执 SHA-256 为 `2595258c9dac9bfeb8ec2b5859bd1fbcbda520046d8f0433df5e4afe2904752b`。
