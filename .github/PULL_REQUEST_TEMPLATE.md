<!-- 算子 PR 标题示例：[S3] AmaxFwdOp · 5/5 已测 · 继续优化。非算子 PR 请按实际范围替换本模板。 -->
<!-- 算子提交请运行 python -B scripts/stages/submit.py <算子名>，用生成并自检通过的 pr.md 发布。 -->
<!-- 完整示例 https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/examples.md -->
<!-- 规则见 docs/guides/stages.md。组员从团队仓或个人 Fork 的 submit/ 分支向 team 提交非草稿 PR，审核通过后会自动合并。 -->

## 本轮进度

- 算子、负责人、技术路线
- 阶段、状态、本轮主要改动
- 正确性与性能覆盖、主指标和目标差距

<!-- 只替换下面的占位行，使用半角竖线，每个主题一条，最多 5 条。三个说明字段各 4 至 160 字。 -->
<!-- 主题可选 整块搬运、流水同步、向量转换、分桶统计、归约、片上容量、启动开销、并行调度、计算受限、验收口径、环境、正确性、其他。 -->
<!-- 状态选 已复现 或 待验证。无遗留问题时单写「- 暂无」。阻塞、有失败用例或 S3 尚未全量达标时必须说明问题。 -->
<!-- 填写示例 https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/examples.md#问题反馈 -->

## 问题反馈

- 主题 | 状态 | 官方 case_id 或算子级 | 现象及证据 | 已试及结果 | 所需支持或下一步

## 证据与自检

<!-- 涉及验收或复测时遵守 docs/acceptance/README.md，写清同输入 GPU 对照、TileOPs 三轮全输出及分布检查、性能中位数的证据位置与缺项。开发成绩单列。 -->

<!-- 逐例参数、样本和经验写在 submission/，这里只需给出路径、复现入口和自检结果。未测全不要报整算子均值。 -->

- [ ] 目标为 Teeeio/advanced_compiler_agent 的 team，仅修改一个算子的 submission 目录
- [ ] 已用 scripts/stages/submit.py 按最新 team 核对材料和正文，已检查本地 report.md 和 overview.svg（两者不提交）
- [ ] 数据对应实际实现与环境，未测、失败和回退已说明，无凭据及内部资料
- [ ] S4 已提交复现说明与逐例经验。其余阶段按现有证据交接
