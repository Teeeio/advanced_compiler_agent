# 正确性用例

- 用例：`tests/ops/test_sampling.py（sampling_from_probs + speculative 10 passed）`
- 复现：`pytest tests/ops/test_sampling.py --tileops-device=npu -q -k 'sampling_from_probs or speculative'`
- 本机结果：10 passed（2026-12-14，CANN 9.2 + 卡 6）；全文件 `54 passed, 2 skipped, 1 failed`，
  唯一失败 `test_top_k_top_p_mask_refuses_a_row_it_cannot_hold` 在基线代码上同样失败，与本轮无关。
- 额外对比：`sampling-opt-20261209/verify_fallback_1214.py`（正常 W + 零质量行强制兜底，逐 bit 相同）。
