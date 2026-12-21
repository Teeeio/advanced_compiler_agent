# 新算子交付模板

仅在新增算子时复制本目录到 `operators/<算子名>/`。对于已有算子的迭代，请使用[实验模板](../)和[提交流程](../../CONTRIBUTING.md)。

- [MANIFEST.yaml](MANIFEST.yaml) 记录版本、负责人、分类、正确性、精度和原始申报。填写指标时用比例，注明 `perf.unit: ratio`。
- [验收报告](验收报告.md) 记录逐例证据。申请豁免时补齐评估和同输入性能对照。
- `kernel/` 保留内核快照和源码来源。`tests/`、`precision/`、`perf/` 分别保存正确性、精度和性能材料。

在仓库根目录运行 `python scripts/validation/check_manifest.py <算子名>`。新增算子会改变总表范围，维护者审核后运行 `python scripts/validation/generate_index.py` 同步索引和首页。
