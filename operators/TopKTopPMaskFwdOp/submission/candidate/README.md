# TopKTopPMaskFwdOp · rank34 复现

原迁移由 lixing 完成，wangsicheng 接手，wuzhipeng 负责本次优化和整理。沿用交接版 AscendNPU-IR 路线。当前为 S3 开发结果，尚未独占锁频复验。

## 装载与检查

1. 在重构仓根目录运行下列命令。核对 8 个用例的 ID、种子、参数、输出和流量，确认实现摘要与 [environment.json](../environment.json) 的 `artifact_sha256` 一致。

   ```sh
   python -B scripts/stages/check.py TopKTopPMaskFwdOp --describe
   python -B scripts/stages/check.py TopKTopPMaskFwdOp
   ```

2. 使用[公开基座 43376c19](https://github.com/xiaolv-667/advanced_compiler_agent/tree/43376c19a37a2e508d2741dd9140585365466ef1/TileOPs-ascend950) 的独立副本。把本目录 `src/` 按相对路径覆盖到该副本的 `TileOPs-ascend950/src/`。同时更新 `sampling/top_k_top_p_mask_snapshot.py` 和 `sampling/top_k_snapshot_kernels.py`。新版已移除一项工作区参数，不能与旧包装器混用。其余依赖来自基座。
3. 环境为 Ascend950PR_9579、驱动 25.7.rc1.10、CANN 全组件 9.2.0、Python 3.12.9、TileLang 0.1.15、torch 2.13.0+cpu、torch-npu 2.13.0.rc1。对照环境记录中的 `loaded` 核实两个模块路径和文件哈希。检查 `TopKTopPMaskFwdOp/ascend` 注册和实际调用均为 `AscendTopKTopPMaskSnapshotKernel`。本次未单独复测 TopKMask 算子。

## 复验入口

在获授权的空闲卡上，按仓库 [设备复现指南](../../../../docs/reproduce.md) 完成环境和互斥检查。进入基座的 `TileOPs-ascend950`，指定任务归属和两个互不相同、尚未创建的绝对路径。确认首条命令覆盖全部 8 例且正确后，再单独执行第二条。

```sh
python scripts/benchmark_ascend.py --owner "${RUN_OWNER:?}" --run-dir "${VERIFY_DIR:?}" --op TopKTopPMaskFwdOp --verify-only
python scripts/benchmark_ascend.py --owner "${RUN_OWNER:?}" --run-dir "${PERF_DIR:?}" --op TopKTopPMaskFwdOp
```

上述为项目复验入口。本轮开发包通过基座的 `benchmark_case` 和开发计时器调用同一实现，按声明字节数与用例 ID 排序，先逐例核对 `masked_logits`，再独立测量。按种子重建输入，核对 `eval_roofline()` 返回值。每例预热 3 次，测 15 次，每窗刷 1 GiB 缓存。取 FFTS 设备忙时区间并集，重叠任务不重复计时，编译与 CPU 参考不计入。设备空任务时间不扣除。

[计分记录](../results.jsonl)仅来自 `topkp20261230095422`。单例 MBU 百分数为 `declared_bytes / (mean(samples_ms) × 1e-3) / 1.6e12 × 100`，8 例等权。换环境、实现或协议后须重新全测。参见[优化经验与性能瓶颈](../experience.md)。
