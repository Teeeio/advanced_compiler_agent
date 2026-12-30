# 工具入口

验收和复测用 [acceptance.py](validation/acceptance.py) 核对来源、生成空表、复算结果。按[复测步骤](../docs/acceptance/tileops.md)接入原生比较器。以下历史交付包的检查、复现与索引脚本只用于追溯。

在仓库根目录执行。分阶段提交使用 Python 3.10+，无需 NPU。请先查[提交步骤](../CONTRIBUTING.md)与[阶段规则](../docs/guides/stages.md)，把示例算子和署名换成实际值。

| 当前提交 | 命令 | 写入范围 |
|---|---|---|
| 查任务 | `python -B scripts/stages/check.py --list` | 只读 |
| 查规则和用例 | `python -B scripts/stages/check.py AddFwdOp --describe` | 只读 |
| 首次准备 | `python -B scripts/stages/check.py AddFwdOp --init --owner your-github-name --route OpenTileIR` | 创建提交目录与元信息 |
| 读取官方结果 | 按[导入说明](../docs/guides/import-run.md)调用 `import_run.py` | 输出环境和逐例记录 |
| 更新摘要并自检 | `python -B scripts/stages/check.py AddFwdOp --seal` | 更新 `submission.json` |
| 核验已有提交 | `python -B scripts/stages/check.py AmaxFwdOp` | 只读 |

## 历史交付和旧实验

以下工具供追溯旧版资料。复算历史实验时将 `dir` 设为 `operators/<算子名>/experiments/<实验ID>` 的实际路径。

| 任务 | 命令 | 写入范围 |
|---|---|---|
| 检查现有交付包 | `python scripts/validation/check_manifest.py MinPMaskFwdOp` | 只读 |
| 比对清单、总表和首页 | `python scripts/validation/generate_index.py --check` | 只读 |
| 维护者重建总表 | `python scripts/validation/generate_index.py` | 首页统计和 `reports/` 下的两份索引 |
| 生成实验对比 | `python scripts/generate_report.py "$dir"` | 本轮 `report.md` |
| 检查单次提交 | `python scripts/check_submission.py "$dir"` | 只读。提交后可加 `--base origin/team` |
| 复算 MinP 档案 | `python scripts/replay_minp.py --check` | 在[示例分支](../CONTRIBUTING.md)只读比对两份导出文件 |
| 运行提交规范测试 | `python scripts/test_submission.py` | 临时目录 |

[安装与恢复](../docs/guides/setup.md)及[设备复现](../docs/reproduce.md)需要单独配置环境。`validation/run_*.sh` 会调用历史脚本，使用前确认设备映射和结果写入路径。
