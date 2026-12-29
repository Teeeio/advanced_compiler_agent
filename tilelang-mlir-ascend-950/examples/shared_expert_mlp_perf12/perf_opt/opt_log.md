# SharedExpertMLPFwdOp — Stage 4 Round 12: Stock 自动 Mix 单 Launch 探针、Memory PMU 与配置小测（无采纳）

**Task dir** `examples/shared_expert_mlp_perf12` · **基线 = 交付件** `cand_silu.py`
sha256 `11d5443d55a622348cf51be69758192b27ac2110ad35ccf0d77b45224ba4f7c6`。
**结论：无新改动被采纳；交付件保持 `11d5443d…`，MBU 4 例均值 88.474% 不变**。

---

## R12.1 Stock 自动 Mix 单 Launch 原型（不写 T.Cube/T.Vector，无 ScopedMix）

- **可以编译**：stock `venv-ascend950` tilelang 0.1.15 下，同一 `@T.prim_func` 内写
  Phase1（gate_up gemm + `T.dual_copy` epilogue 写 ACT）+ Phase2（down gemm）可编成单 `__mix__(1,2)` kernel，
  且编译器自动插入 Cube/Vector 划分与 dual_copy 周围本地 intra 同步：
  AIC：`l0c2ub` → `intra_arrive(PIPE_FIX,1/17)` → … → `intra_wait(PIPE_MTE2,16/0)` → Phase2 ACT loads；
  AIV：`intra_wait(PIPE_V,1)` → SimdVF → `ub2gm(ACT)` → `intra_arrive(PIPE_MTE3,0)`。
- **但全局屏障在 stock assign_core/调度下无法正确表达**（生成码 / 报错证据）：
  1. AIC-only mode0 屏障 `set/wait(0,"PIPE_FIX",15)` 能编且落在 AIC，但生成顺序为
     `48-49 AIC inter arrive/wait → 50-51 intra_wait(16,0) → Phase2`：**AIC 在本地 AIV 写完 ACT 之前就过了全局屏障**
     → Phase2 跨块读其它块 ACT 存在竞态（只保证 AIC 自身 phase1 结束）。
  2. 手工 AIV→AIC 同 flag：`set(2,"PIPE_MTE3",15)` + `wait(2,"PIPE_M",15)` → assign_core **Fatal**：
     “flag 15 resolves to both Vector and Cube cores; all matching calls must run on the same core”。
  3. `set(2,"PIPE_MTE3",15)` + `wait(2,"PIPE_MTE2",15)` 能编，但 **wait 与 arrive 都落在 AIV**
     （生成码 line 80 wait 在 line 88 arrive 之前 → 死锁/无效，AIC 无等待）。
  4. AIC 屏障改用 `PIPE_MTE2` → Fatal “PIPE_S and PIPE_MTE2 are ambiguous in a mixed kernel”。
  5. 在屏障前加 dummy ACT copy 试图强制 intra_wait 提前：调度器把 dummy copy 移到 Phase2 循环后
     （line 73），屏障仍在 intra_wait 之前，顺序未改变。
- **结论**：stock 自动 Mix 机械上可编成单 launch（且 `dual_copy` 直通无需 RAW），但 stock 的 assign_core/InsertSync
  无法把“等所有块 AIV 写完 ACT”的全局屏障排在 AIC Phase2 之前；因此该原型**功能上必然有竞态，未作为可用路径**，
  也未进行性能测量。路线 1（单 launch / 2-Half）仍需编译器改动（ScopedMix 或 assign_core 支持跨核屏障调度）。

## R12.2 Memory PMU（raw Memory CSV；`read_main` 与 `GM_to_L1` 完全相等，单位换算后逐字节对账）

| kernel | read_main (MB) | 权重声明 (MB) | 重复读 A/ACT (MB) | 重复读占比 | 写 (MB) |
|---|---:|---:|---:|---:|---:|
| glm45-t32 gate_up (24 blk) | 39.32 | 31.46 | A ×24 = 7.86 | **20.0%** | 0 |
| glm45-t32 down (27 blk) | 18.38 | 15.73 | ACT ×27 = 2.65 | **14.4%** | 0.32 |
| ds-v3-t32-bf16 gate_up (26 blk) | 70.65 | 58.72 | A ×26 = 11.93 | **16.9%** | 0 |
| ds-v3-t32-bf16 down (28 blk) | 33.03 | 29.36 | ACT ×28 = 3.67 | **11.1%** | 0.46 |
| kimi-k2-t1 gate_up (28 blk) | 529.6 | 528.5 | A ×28 ≈ 0.4 | ~0.1% | 0 |

- 每块都从主存/MTE2 重读 A（0.33/0.45 MB）或 ACT（0.098/0.131 MB），所以 decode 的形状
  **实际 MTE2 读流量比声明字节多 11–20%**（例如 glm45 gate_up 39.32MB vs 权重 31.46MB）。
- 这解释了为什么 decode 的“声明 MBU”偏低：MBU 用声明字节，而 MTE2 排空时间由多出 11–20% 的实际流量决定；
  另外两 kernel 各自 1.2–1.6µs fill/drain。kimi-t1 的 A 占比 ~0.1%，所以能到 95.7% MBU。
- 备注：`read_main_memory_datas` 与 `GM_to_L1_datas` 数值相同，无法单凭此表区分 L2 命中与 HBM 实读，
  但它精确等于 MTE2 管道搬运字节（权重 + 每块 A/ACT）。

## R12.3 配置小测

| 配置 | 实测 | 判定 |
|---|---|---|
| glm45 `gu_bk=320, gu_ns=3` | gate_up 24.695 / T_op 37.398 vs 同会话 base 37.312 | 无收益（更慢） |
| glm45 `down_ns=4` | 单轮 36.682 vs 37.312 看似更好；**交替 A/B 3×2 rep 中位**：base 36.181（[35.67,35.92,35.98,36.39,36.41,36.91]）→ cand **36.667**（[36.04,36.25,36.65,36.69,36.74,36.95]），**+1.34% 更慢** | 否决 |
| ds-v3-t32-bf16 `down_ns=4` | 64.112 vs 同会话 base 64.225（round8 基线 63.480） | 否决 |

## R12.4 结论

- 本轮无采纳；交付件保持 `11d5443d…`，MBU 4 例均值 **88.474%**（t1 95.721 / t32-bf16 87.624 / t32-fp16 88.346 / glm45 82.204）。
- Stock 自动 Mix 单 launch 不是“写在一起就能跑对”：编译能过但跨块 AIV→AIC 全局屏障在 stock assign_core 里
  无合法落点（屏障顺序太早/flag 冲突/误落 AIV）；只能等编译器支持。
- Decode 的声明-MBU 上限由 **实际 MTE2 流量（+11–20% A/ACT 重读）** 与 **双 kernel fill/drain（2.6–2.8µs）** 共同决定；
  A/ACT 重读与核数/块数绑定（块数越少重读越少但流数不足），没有免费午餐。
