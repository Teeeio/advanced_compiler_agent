# 分阶段提交试点

当前接收 AmaxFwdOp、FusedMoEExpertsFwdOp、FusedMoEFwdOp。使用 [team](https://github.com/Teeeio/advanced_compiler_agent/tree/team) 开分支。原验收包和旧实验保留原样。提交范围限于一个算子的 `operators/<算子名>/submission/`。

[实时进度与逐例报告](https://github.com/Teeeio/advanced_compiler_agent/blob/stage-reports/reports/README.md) · [工作流](https://github.com/Teeeio/advanced_compiler_agent/actions/workflows/operator-stage.yml) · [可信用例](../../scripts/stages/cases.json)

## 一次提交

1. 创建 `submit/<算子名>-<简述>` 分支。一个 PR 内可以反复修改和推送。未准备好合并时保持 Draft。
2. 更新实现与本轮材料。原文件直接更新，历史由 Git 保留。不得提交私有依赖、凭据、内部地址和整套环境。
3. 用 Python 3.10+ 执行 `python -B scripts/stages/check.py AmaxFwdOp`。替换算子名。校验不需要 NPU。提交到 team 的 PR 后由受信的 team 脚本重新检查。
4. 失败时查看机器人在 PR 中的回执和 Actions 运行摘要，按提示修正后在原分支继续推送。合并且报告发布后，回执会给出本版成绩、薄弱用例、下一步和对应版本的报告链接。GitHub [通知设置](https://github.com/settings/notifications) 中启用参与讨论及被提及的邮件通知。Actions 自带运行状态邮件另行设置。
5. 非草稿、同仓、受信成员的 submit 分支通过检查后自动 squash 合入。其他分支或外部 PR 仅检查。框架变更、验收确认和豁免申请另走维护者审核。

## 提交材料

`submission.json` 记录当前工作。示例中的摘要请换为真实值，文件使用 UTF-8、LF。

```json
{
  "operator": "AmaxFwdOp",
  "owner": "wuzhipeng",
  "stage": "migration",
  "route": "OpenTileIR",
  "status": "active",
  "summary": "完成归约入口移植，尚未编译。",
  "next": "验证双缓冲读写。",
  "blocker": "",
  "candidate_sha256": "<实现文件的 SHA-256>"
}
```

状态可选 active、blocked、review。只有 blocked 填写 blocker。进度与阻塞分开统计。路线允许 AscendNPU-IR 或 OpenTileIR。试点按算子保留一个当前快照，换路线时从新路线的证据起算。

| 阶段 | 最低材料 |
|---|---|
| S1 migration | 元信息与 candidate/ 下的实现文件，允许没有测量和经验 |
| S2 correctness | 另交 environment.json、results.jsonl 和元信息中的 results_sha256，写明已验证和失败记录 |
| S3 optimization | 至少一例可核对的性能实测。可部分覆盖，经验可以继续补充 |
| S4 candidate | 全部官方用例正确且平均达到目标。另交 candidate/README.md 复现说明和 experience.md，按「优化原理」「实测结果」「局限与回退」「下一步」分章节，带实际 Case ID |
| S5 accepted | 提交者不能自报。由维护者按正式验收条件确认，试点不自动授予 |

实现入口分别为 `amax.py`、`fused_routed_expert.py`、`fused_moe.py`。复用原计时器输出，文件摘要可运行 `sha256sum candidate/*.py results.jsonl`，Windows 使用 `Get-FileHash`。修改实现后不得沿用旧成绩。

## 数据与计分

以 [479b66f5](https://github.com/xiaolv-667/advanced_compiler_agent/tree/479b66f5396335d074ea5dbf6fc25aab64c862ca/TileOPs-ascend950/src/tileops/manifest/spec) 的冻结输入、类型、参数、种子和计算量为准。当前三个试点均使用平均 MBU ≥ 90%。其他算子上线前由维护者登记独立分类、阈值和用例，禁止套用本批规则。

- 每行一个官方 case_id。measured 保留全部计时样本和对应的 records，verified 仅计正确性。failed、skipped、unmeasured 写明 reason。报告自动补列未提交的用例。任何缺项均不生成整算子均值。
- 使用每例设备忙碌时间的算术平均数。用声明字节数除以平均秒数与 1.6 TB/s 的乘积，换算为 MBU 百分数，再按所有 Case 等权平均。模型仅供分组。核对 MFU 时使用 378.4704 TFLOP/s。Amax 预热 3 次采样 15 次，MoE 预热 2 次采样 5 次，每次冲刷 1 GiB。
- 自动检查验证材料自洽性，无法证明材料来源真实或设备独占。成绩保留为开发实测。报告保留最近可比最佳值及其提交，不拼接不同版本。没有重新运行 NPU，不写入生产经验库。
- 提交 Agent 负责整理原理和经验。合并后由脚本从证据提取模型分组、覆盖率、短板、达线差距和下一步。报告分支只存生成物。发布中断可在 team 手动重跑 Operator stage，原成绩不受影响。
