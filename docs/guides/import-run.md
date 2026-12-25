# 从官方 Ascend 运行目录导入测量

适用于 [benchmark_ascend.py](../../TileOPs-ascend950/scripts/benchmark_ascend.py) 生成的一次运行。已有符合[分阶段规则](stages.md)的平铺记录时可跳过本工具。导入全程离线，只读 JSON，不加载候选代码，不占用设备。

## 使用步骤

1. 在测量前按[提交规则](stages.md)固定候选实现。核对设备实际加载的实现，保存当时的 `candidate_sha256` 和实现标签。已更换代码或缺失当时指纹时，不要用当前代码补算旧成绩。
2. 在仓库根目录用 Python 3.10+ 操作。准备好独立的原始运行目录，内含 `environment.json`、`sources.json`、`results.jsonl`、`receipt.json`。保持整个目录原样，即使其中包含其他算子。原始目录留在本地。
3. 将示例中的算子、运行目录、实现标签与 64 位十六进制指纹替换为本轮实际值。以下 Bash 命令用 `RUN_DIR` 和 `ARTIFACT_SHA256` 表示本轮运行目录和保存的指纹。默认实现叫 `tileops`，使用自定义实现时指定运行时注册的标签。

```bash
python -B scripts/stages/import_run.py AddFwdOp "$RUN_DIR" --tag tileops --artifact-sha256 "$ARTIFACT_SHA256"
```

工具只在 `operators/AddFwdOp/submission/` 写入 `environment.json` 和 `results.jsonl`。已有这两份文件之一时默认拒绝覆盖。确认旧版已经留存后，才能在命令末尾追加 `--replace`。没有重跑的用例不从旧版补齐。

命令使用交付名。对于 `DSADenseFwdOp` 和 `FP8QuantPerTokenGroupFwdOp`，导入时分别读取运行目录中的注册名 `DSADecodeWithKVCacheFwdOp` 和 `FP8QuantFwdOp`，使用注册名核对种子，不改写实测输入。

4. 检查生成记录，按真实进度填写 `submission.json` 和经验。运行下列命令更新摘要并自检。导入不会替你提交、合并或标记正式验收。

```bash
python -B scripts/stages/check.py AddFwdOp --seal
python -B scripts/stages/check.py AddFwdOp
```

## 如何处理异常

- 同一次导入只读取指定标签，不能用 `reference` 作为候选。某例缺标签、缺样本或工作量与冻结清单不符时，回到原始运行排查。
- 正确性检查通过且仅运行 `--verify-only` 时只生成 `verified`，不填性能。性能记录使用[官方计时协议](../../TileOPs-ascend950/benchmarks/ascend/timing.py)，预热 3 次、冲刷 1 GiB、15 次独立采样。
- `FusedMoESharedExpertFwdOp` 的有效访问字节数与本轮路由有关。导入时需要逐例实测的 `active_experts`，支持用例、指定实现或测量记录中的直接字段或 `roofline_data_terms.active_experts`。官方 runner 未导出此字段时，请从该轮留存的路由证据手工转换。缺少真实记录就先交正确性结果或重新采集，不要用专家总数或其他轮次推算。
- 整次回执未通过时，失败用例保留为 `failed`，其他结果标记 `unmeasured`，不给成绩。回执或源文件清单缺失时停止导入。完整跟踪和错误栈只在本地查看。
- 生成文件只保留必要版本、指纹、选中用例、正确性和计时数据，不附加运行命令、预留凭据、锁频配置和本地路径。运行目录的 `sources.json` 文件摘要记录为 `source_sha256`，实测候选指纹另存为 `artifact_sha256`。
