# FusedMoEExpertsFwdOp 复现说明

这里保留公开交付的[算子入口](https://github.com/Teeeio/advanced_compiler_agent/blob/0626e3ec76a45dde173d73c2cd7f0efcfe917400/03-算子交付/FusedMoEExpertsFwdOp/kernel/ops/moe/routed_expert/fused_routed_expert.py)，同时引用该提交的[完整内核清单](https://github.com/Teeeio/advanced_compiler_agent/blob/0626e3ec76a45dde173d73c2cd7f0efcfe917400/03-算子交付/FusedMoEExpertsFwdOp/kernel/SOURCE.md)和[复测步骤](https://github.com/Teeeio/advanced_compiler_agent/blob/0626e3ec76a45dde173d73c2cd7f0efcfe917400/03-算子交付/FusedMoEExpertsFwdOp/tests/README.md)。两个 MoE 算子共享运行树及 MoE Ring 编译扩展，仅替换入口文件无法复现成绩。

1. 在独立目录检出 `Teeeio/advanced_compiler_agent` 的 `0626e3ec76a45dde173d73c2cd7f0efcfe917400`。核对本目录 `fused_routed_expert.py` 与该快照的入口文件字节一致。
2. 按复测步骤从 `TileOPs-ascend950` 创建独立副本，以 `479b66f5396335d074ea5dbf6fc25aab64c862ca` 为基线，使用 `prepare_r34.py` 同时装入两份共享实现。用临时目录加载扩展，验证 `scoped_mix=true`。
3. 对照上一级的 `environment.json`，在获准使用且空闲的单张 950PR 上复测 `--op both --all`。核实运行树和测量脚本的 SHA-256，按算子名筛选该轮所有记录。

上一级的 `results.jsonl` 与快照中的 [R35 原始结果](https://github.com/Teeeio/advanced_compiler_agent/blob/0626e3ec76a45dde173d73c2cd7f0efcfe917400/03-算子交付/FusedMoEExpertsFwdOp/perf/r35.jsonl) 字节一致，采用整轮实测数据。用例内 5 次设备计时取均值，算子内各用例等权。该轮属于开发复测。
