# PagedKVCacheWriteFwdOp 迁移快照（S1）

来源：旧仓最新 `paged_cache_write_perf6` 采纳版 `perf6-final-c3merge`（`_paged_cache_write_kernel.py` sha256 `91b86210…`；比旧交付 perf5 `c68e86f0…` 更新），路线 AscendNPU-IR。实现文件按 `TileOPs-ascend950/src/` 相对路径放在 `candidate/src/` 下。

尚未在新仓 950PR 开发环境运行。先按 `scripts/stages/check.py PagedKVCacheWriteFwdOp --describe` 获取官方 7 例，在 CANN 9.2.0 + Python 3.12.9 + TileLang 0.1.15 环境核对加载路径与注册名，跑 Verify 和 3/15 采样后再升级阶段。
