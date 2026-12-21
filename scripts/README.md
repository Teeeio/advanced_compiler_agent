# 工具入口

以下命令在仓库根目录执行。单算子实验使用 `dir=operators/<算子名>/experiments/<实验ID>`，替换为实际目录。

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
