<!-- 算子 PR 标题示例：[S3] AmaxFwdOp · 5/5 已测 · 继续优化。非算子 PR 请按实际范围替换本模板。 -->
<!-- 完整示例 https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/examples.md -->
<!-- 规则见 docs/guides/stages.md。组员从团队仓或个人 Fork 的 submit/ 分支向 team 提交非草稿 PR，审核通过后会自动合并。 -->

## 本轮进度

- 算子、负责人、技术路线
- 阶段、状态、本轮主要改动
- 正确性与性能覆盖、主指标和目标差距
- 局限、阻塞和下一步

## 证据与自检

<!-- 逐例参数、样本和经验写在 submission/，这里只需给出路径、复现入口和自检结果。未测全不要报整算子均值。 -->

- [ ] 目标为 Teeeio/advanced_compiler_agent 的 team，仅修改一个算子的 submission 目录
- [ ] 已运行 python -B scripts/stages/check.py 算子名，核对本次差异和公开范围
- [ ] 数据对应实际实现与环境，未测、失败和回退已说明，无凭据及内部资料
- [ ] S4 已提交复现说明与逐例经验。其余阶段按现有证据交接
