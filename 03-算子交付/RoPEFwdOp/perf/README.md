# 性能数据

- 生产报告：`20261201_123334_234015_RoPEFwdOp`（`prof_mode=msprof`，单次）
- 完整逐 case 数据：`perf.json`
- 调优日志：`opt_log.md`（round 10 内容来自 `examples/rope_perf10/perf_opt/`；2026-12-28 Round 11 已追加到本文件）
- 结构化记录：`perf_records.jsonl`（append-only，含 baseline/final/候选；2026-12-28 追加 round 11 final 7 行，candidate_id `r11-final-04a2cddb`）
- 优化经验方法：`../perf_opt/优化方法.md`
- 2026-12-28 round 11 本地实测证据：`local_20261228/{base,cand_l2,store_only,load_only,final_v1,final_v2,final_snapshot_5rep}.json`（7 例算术平均 MBU 68.43→94.46%，本地无锁频 msopprof，5 rep 中位）
- 2026-12-29 复测（同一 04a2cddb 快照）：`local_20261229/final_snapshot_5rep.json`（7 例等权算术平均 MBU 95.819%，4/7 ≥90%，本地无锁频 msopprof，5 rep 中位）
- 2026-12-31 复测（同一 04a2cddb 快照，CANN 9.2.1 + venv-ascend950）：`local_20261231/final_snapshot_5rep.json`（7 例等权算术平均 MBU 94.369%，4/7 ≥90%，本地无锁频 msopprof，5 rep 中位；逐例 3.893/41.580/41.250/69.815/32.435/3.490/7.285 µs）
- 框架侧任务目录：`tilelang-mlir-ascend-950/examples/rope_perf11/perf_opt/`（opt_log.md、RoPEFwdOp.py、cand_*.py、results/、experiments/）
- **口径**：T_op = 一次算子调用内全部 launch 的 kernel Task Duration 之和；MFU/MBU 按报告 acceptance；本轮 round 11 的汇总口径为 **7 例等权算术平均 MBU**。
- **限制**：仓规要求 ≥3 次取中位；`perf.json` / `MANIFEST.yaml` 为 2026-12-01 单次正式报告，round 11 的本地无锁频数字未覆盖它们，待正式锁频环境复测回填。`MANIFEST.yaml` 的 `perf.mfu/mbu` 取主 case 的单次值。
