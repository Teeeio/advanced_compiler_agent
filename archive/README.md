# 历史资料与路径对照

本目录保留早期方案、阶段报告和 GPU 镜像。历史文件中的分支、站点和操作指令仅供追溯。当前流程见[贡献指南](../CONTRIBUTING.md)和[复现指南](../docs/reproduce.md)。

| 原路径 | 新位置 |
|---|---|
| `01-验收总览` | [算子总表](../reports/) · [未达标与豁免](../reports/gaps.md) |
| `02-验收口径` | [验收标准](../docs/acceptance/) |
| `03-算子交付/<算子名>` | [operators](../operators/) 下的同名目录。新增算子模板移至 [templates/operator](../templates/operator/) |
| `04-一键验收` | [scripts/validation](../scripts/validation/)，总表由 `generate_index.py` 生成 |
| `05-结果留痕/<日期>` | [reports/runs](../reports/runs/) 下的同名日期目录 |
| `06-交付说明` | [团队指南](../docs/guides/) · [旧版开发关系](docs/development-model.md) · [旧环境说明](docs/original-environment.md) |
| 根目录环境脚本、`env`、`wheels` | [scripts/setup](../scripts/setup/) · [environment](../environment/) |
| 团队算子优化经验总汇 | [knowledge/field-notes.md](../knowledge/field-notes.md) |

原始 JSON、运行日志与测量时记录的路径键保留原值。阅读历史 `verify_source` 时，用上表替换开头的目录名，其余部分保持不变。[原始树](https://github.com/Teeeio/advanced_compiler_agent/tree/95dd4bcc1c8bb128dc009844bd5a8aa42c96d4c0)可用于比对。

## 早期材料

- [首批 11 个算子](docs/batch-20261210.md) · [实现位置](docs/LANDING_POINTS.md) · [阶段记录](docs/PROJECT-STATUS.md)
- [迁移评估](ascend950-eval/) · [MLA 反向实验数据](mla_bwd_opt/perfjson/) · [历史 GPU 镜像](gpu_mirror_950pr/)
- [RoPE Round 11 旧 7 例开发复测](rope-round11-development/) · 固定用例、原始样本和离线复算
- 镜像里的符号链接保留原站点路径。当前 GPU 参考请使用 [TileOPs](../TileOPs/)。
