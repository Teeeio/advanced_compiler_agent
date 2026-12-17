# 精度

- 度量：`rel_err`
- 阈值：`0.01`
- 最差：`0.000977`
- 来源：3 次生产报告（`20261217_070307` / `070413` / `070519`）的 correctness 用例（`max_abs_err` 字段，均 8/8 passed）
- **限制**：本机无 GPU，无法按仓规跑 GPU 参考实现 vs 950PR 的逐 case 比对；当前比对对象是 Stage 3/5 使用的 PyTorch golden（同输入、同 dtype）。GPU 侧复跑需在 GPU 机器上补。
