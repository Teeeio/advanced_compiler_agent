# SSDChunkCumsumFwdOp 复现

候选来自[旧仓 #21](https://github.com/xiaolv-667/advanced_compiler_agent/pull/21)。本轮使用 team 的 cf5436e2 快照，在独立副本加载下列文件。实测树还包含 #48 的 FP8 实现。实现指纹见上级目录 submission.json，运行源码清单的摘要见 environment.json。

## 环境与加载

Ascend 950PR 9579，Python 3.12.9，CANN 9.2.0，TileLang 0.1.15，torch 2.13.0+cpu，torch_npu 2.13.0.rc1。先在仓库根目录准备独立运行树。将 runtime 设为新目录中 TileOPs-ascend950 的根路径。

```bash
candidate="$PWD/operators/SSDChunkCumsumFwdOp/submission/candidate"
: "${runtime:?set runtime to an isolated TileOPs-ascend950 checkout}"
cp "$candidate/scans.py" "$runtime/src/tileops/kernels/ascend/mamba/"
cp "$candidate/ssd_chunk_cumsum.py" "$runtime/src/tileops/kernels/ascend/mamba/"
python -B scripts/stages/check.py SSDChunkCumsumFwdOp --describe
```

基线 cf5436e2 的后端入口会重复注册 GLAChunkFwdOp。本轮仅在隔离运行副本的 kernels/ascend/__init__.py 中移除 sequence_modeling 的聚合导入及同名导出，保留 linear_attention。保留原验证器、FFTS 解析器和目标内核。

## 运行

先核对实际导入文件与候选的 SHA-256。使用新输出目录，在运行树下执行以下命令。第二条供站点提供时钟配置后的正式计时使用。

```bash
cd "$runtime"
python scripts/benchmark_ascend.py --op SSDChunkCumsumFwdOp --owner liqianrui --run-dir verify-SSDChunkCumsumFwdOp --verify-only
python scripts/benchmark_ascend.py --op SSDChunkCumsumFwdOp --owner liqianrui --run-dir perf-SSDChunkCumsumFwdOp --clock-config "$CLOCK_CONFIG"
```

本次开发复测使用 benchmarks.api.cases 和 entry 绑定，在每例构造输入前用清单种子调用 torch.manual_seed。使用 benchmark_case 对 tileops 执行 Verify 和输入保护，用独立开发脚本调用 torch_npu.profiler 的 Level1 采集，每个窗口只执行一次目标调用。用 benchmarks.ascend.profile_parser 的 _parse_ffts_profile 解析区间，排除空窗口和包含冲刷操作的样本。频率监视器仅读取记录，使用 ascend950-platform-clock-ffts-dev 标记开发结果。按官方用例和种子对照 PyTorch NPU 参考。预热 3 次，每次调用前在计时窗口外冲刷 1 GiB，保留 15 次 FFTS 设备区间并集。各例用算术平均时延计算双指标，再对用例等权平均。固定分母为 378.4704 TFLOP/s 与 1.6 TB/s。有效 MBU 使用逻辑字节，包含可能由缓存承担的访问。

覆盖 5 个用例，形状、类型、种子和全部样本见 ../results.jsonl。平台默认频率。未执行锁频和同输入 GPU 对照。
