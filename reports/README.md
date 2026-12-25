# 算子进度

已登记 3 项，其中 1 项阻塞，0 项已验收。未登记的算子不计入此表。

点击算子查看模型分组、逐例结果和经验。平均值只取同一版本的完整用例。开发成绩达到目标后仍需确认验收。

| 负责人 | 算子 | 路线 | 阶段与状态 | 已测 | 当前均值 | 目标 | 最佳 | 更新 |
|---|---|---|---|---:|---:|---:|---:|---|
| wuzhipeng | [AmaxFwdOp](operators/AmaxFwdOp.md) | AscendNPU-IR | S3 性能优化 · 阻塞 | 5/5 | MBU 76.216% | 90% | 76.216% | 2026-12-25 |
| wuzhipeng | [FusedMoEExpertsFwdOp](operators/FusedMoEExpertsFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待审核 | 11/11 | MBU 91.166% | 90% | 91.166% | 2026-12-25 |
| wuzhipeng | [FusedMoEFwdOp](operators/FusedMoEFwdOp.md) | AscendNPU-IR | S4 验收候选 · 待审核 | 12/12 | MBU 90.103% | 90% | 90.103% | 2026-12-25 |

## 阻塞与下一步

- **AmaxFwdOp**　受阻于等待空闲且稳定的 950PR，独占和锁频待确认。。 先测长序列 BF16，再做三维 FP16 交错对照。
- **FusedMoEExpertsFwdOp**　重点复核预填充及非均匀路由，补齐正式计时条件。
- **FusedMoEFwdOp**　优先在满足验收条件的环境复核临界成绩。
