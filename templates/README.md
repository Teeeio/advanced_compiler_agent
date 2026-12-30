# 75 算子提交模板

**[先看一份填好的提交和对应报告](../docs/guides/examples.md)** · [逐步提交](../CONTRIBUTING.md) · [字段和阶段](../docs/guides/stages.md)

## 创建自己的模板

在仓库根目录运行，替换算子名和署名。**按下面两种情况选一条命令。** 示例补交原 `AscendNPU-IR` 成果，新路线请写 `--route OpenTileIR`。

```bash
# 首次建包，生成 submission.json、空的 candidate/ 和四份本地草稿
python -B scripts/stages/check.py AddFwdOp --init --owner your-github-name --route AscendNPU-IR

# 有提交目录或只想先看模板，单独生成缺少的草稿
python -B scripts/stages/check.py AddFwdOp --templates
```

**提交目录**是 `operators/AddFwdOp/submission/`。写入实际实现、阶段、摘要和下一步。只有本目录的文件进入算子 PR。

**草稿目录**是 `reports/local/AddFwdOp/`。重复运行保留已有文件。按当前阶段填写，核对本轮证据后再将需要的文件按相同相对路径放入提交目录。不要复制示例中的数值、哈希或署名。可用[官方导入工具](../docs/guides/import-run.md)直接从原始运行目录提取环境与结果，省去手填这两份文件。

| 文件 | 怎么填 | 填写实例 |
|---|---|---|
| `submission.json` | `--init` 在提交目录生成。S1 起必交，附实际源码 | [S3 阻塞](https://github.com/Teeeio/advanced_compiler_agent/blob/4c3aa7c88328a6d37fd1e8d9b4ab76e8753ac4e9/operators/AmaxFwdOp/submission/submission.json) |
| [environment.json](../scripts/stages/templates/environment.json) | S2 起必交。填实测版本、指纹、协议和用例范围。`selected` 与提交的结果行逐一对应 | [Amax 运行环境](https://github.com/Teeeio/advanced_compiler_agent/blob/4c3aa7c88328a6d37fd1e8d9b4ab76e8753ac4e9/operators/AmaxFwdOp/submission/environment.json) |
| `results.jsonl` | S2 起必交。按算子自动列出每个官方用例的参数、种子与固定工作量。核对后填实际状态、正确性与样本。未测行注明原因或省略，失败行保留原因 | [Amax 逐例数据](https://github.com/Teeeio/advanced_compiler_agent/blob/4c3aa7c88328a6d37fd1e8d9b4ab76e8753ac4e9/operators/AmaxFwdOp/submission/results.jsonl) |
| [experience.md](../scripts/stages/templates/experience.md) | S4 必交。按四个标题记录原理、实测、局限和下一步，引用真实用例 ID | [MoE 优化经验](https://github.com/Teeeio/advanced_compiler_agent/blob/469ec2081540bbf1e011d36484a41c6e691820f7/operators/FusedMoEExpertsFwdOp/submission/experience.md) |
| [candidate/README.md](../scripts/stages/templates/candidate/README.md) | S4 必交。列明实现来源、依赖、命令和结果核对办法 | [MoE 复现说明](https://github.com/Teeeio/advanced_compiler_agent/blob/469ec2081540bbf1e011d36484a41c6e691820f7/operators/FusedMoEExpertsFwdOp/submission/candidate/README.md) |

例如 Add 会生成 12 行，第一行 `cnn-feat-broadcast-bfloat16` 的输入为 `16×256×56×56`，偏置为 `256×1×1`。这些是待核对的用例定义。草稿中没有实测值。所有 `【待填】` 提示须替换，不能把未完成的模板提交为证据。

## 预览自动报告

拿现有算子试一次，离线生成报告，不占卡。自己的算子完成[封存与自检](../CONTRIBUTING.md)后也可以这样查看。

```bash
python -B scripts/stages/check.py FusedMoEExpertsFwdOp --preview
```

打开 `reports/local/FusedMoEExpertsFwdOp/` 中的 `report.md` 和 `overview.svg`，[核对覆盖、目标差距和逐例结果](../docs/guides/examples.md#可视化报告)。合并后的线上报告另附版本链接与历史最佳。PR 使用[内置模板](../.github/PULL_REQUEST_TEMPLATE.md)，无需手写或提交报告。

## 历史协议

[旧实验模板](legacy/) 仅供复算 `experiments/<实验ID>/`。本轮 75 个算子使用上面的新模板。

旧版 `report.md` 由脚本生成，详见 [MinP 历史复算](https://github.com/Teeeio/advanced_compiler_agent/pull/1)。只有新增算子时才使用 [operator/](operator/)。
