# MLAVarlenBwdOp 迁移快照（S1）

来源：旧交付 `operators/MLAVarlenBwdOp/kernel`（对应本地最新 perf9 `p0c-bn96-l0a-p`，`_bwd_kernel.py` sha256 `58e66923…`），路线 AscendNPU-IR。实现文件按 `TileOPs-ascend950/src/` 相对路径放在 `candidate/src/` 下。

尚未在新仓 950PR 开发环境运行。先按 `scripts/stages/check.py MLAVarlenBwdOp --describe` 获取官方 4 例，在 CANN 9.2.0 + Python 3.12.9 + TileLang 0.1.15 环境核对加载路径与注册名，跑 Verify 和 3/15 采样后再升级阶段。
