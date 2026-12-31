# Mamba2FwdOp OpenTileIR 环境修复、复测与后续结构研究

## 优化原理

当前已发布计分实现保持 BT128 加权输入、K128/N64 块状态、W2048 状态传递和 BM256/BK128 扫描；上一轮只修复环境并复测，五个计分 kernel/helper 字节与原始实现一致。本轮结构研究围绕 state passing 串行链展开：round2 尝试内部 Q128 scan 加 fusedN128 前缀生产，round3 尝试下一 chunk STATE 预取流水与 chunk-end decay 预加载。分段 summary+carry 与 tuple-scan 并行前缀仅做离线设计/静态审查，未实现成可运行候选，也没有收益声明。

## 实测结果

已发布 canonical 记录仍为 2026-12-31 物理卡4、逻辑卡0 的 S3 开发复测：8/8 双输出通过，每例 3 次预热、15 个官方清缓存设备区间并集样本，等权 MBU 17.3741%，未达 90%。环境为 Python3.12.9、torch2.13.0+cpu、torch_npu2.13.0.rc1、TileLang0.1.15、CANN 组件9.2.0、驱动26.2.rc1；共享未锁频，不是正式验收，也不是当轮 canonical 全量复测。

本轮独立研究证据保存在 `candidate/research/scan_round2.md`、`candidate/research/state_round3.md` 与只读 kernel 摘录 `candidate/research/kernels.md`，全部标记 `experimental_not_adopted`，不覆盖 PR173 canonical 记录。round2 组合 `internalQ128scan+fusedN128prefix` 在两个独立全8窗口均 8/8 双输出通过并保留全部 15 对 AB 样本：对保留 Tri128 的每例 median 收益均值 19.68%（对已发布 PR173 weightedT128 为 28.24%），但不同窗口的均值长尾明显，且分别有 2 例和 1 例均值回退，不能判为稳定整算子改善，默认开发回退继续保持 Tri128。

round3 两个候选均完成 Phase 1 全8用例双实现正确性通过，但 Phase 2 只计时两个代表用例，不存在全8性能均值。prefetch 首次窗口 `run-prefetch-paired` 的 FP16 出现极端长尾，中位回退 -13.89%，仅作为不稳定证据；重复窗口 `run-prefetch-repeat` 中位收益仅 +0.966%（FP16）与 +1.598%（BF16），均低于 3% 内部阈值，不采用。preload decay 窗口两代表用例中位分别回退 -9.72% 与 -13.65%，不采用。所有慢样本与回退均保留，没有删离群点或平均 ratios。

## 局限与回退

共享未锁频；观察到另一 Python 进程占用约13.4GiB显存，影响未定，不是正式验收。已发布实现保持 BT128 入口；round2 组合与 round3 两候选均未采用，不暗示同算子新实现被采用。tuple-scan one-kernel 并行前缀受当前 OpenTileAS 后端单输入单输出 scan 限制（已独立核实，仅证明该 one-kernel 方案阻塞，不能推广为所有并行前缀不可行）；register gather 亦缺通用 lowering。分段 2-pass/3-pass summary+carry 仅计划文档，无实现代码、未编译、未测试、收益未知。

尚缺正式全量 pytest、同输入 GPU 参考三轮 compare_three 全输出与分布检查、独占和锁频条件、正式中位数协议。原 AscendNPU-IR 成绩与旧环境样本在 Git 历史及 `candidate/history_20261230.json` 中单列，不混用。卡0同步阻塞、卡2/3设置设备失败的旧记录保留；不重置设备或恢复旧预约。

## 下一步

用户已转向 TopKTopPMaskFwdOp；Mamba2FwdOp 保持 S3 optimization / blocked，当前阶段收束。后续若恢复 Mamba2，先在稳定登记窗口复核 round2 组合的均值长尾与回退，再决定是否值得投入；后端 tuple-scan/register gather 解锁需单独评估和授权，不盲改全局编译器。正式验收按团队统一口径另做，不以 S3 开发研究或负试验替代达标。
