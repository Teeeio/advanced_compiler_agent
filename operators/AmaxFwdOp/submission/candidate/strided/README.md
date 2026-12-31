# AmaxFwdOp · R35 对照组复现

**S3 开发实测，非连续输出能否用于验收待确认。** R35 全量实验的 `base` 组正序平均 MBU 80.406004%，反序 80.150124%，两次等权平均 **80.278064%**。90% 目标尚差 9.721936 个百分点。本目录只重建该组。原[连续输出版本](../README.md)保留独立入口。

| 用例 | 生效实现 | 块数 | 输出步长 / 起始偏移（元素） |
|---|---|---:|---:|
| long-seq-bfloat16 | R19 relay，每块两行，首行先写回 | 32 | 256 / 256 |
| 3d-multidim-float16 | R25 tail，额外行先归约前三个平面，再合并末平面 | 56 | 256 / 256 |
| hidden-state-float16 | R14 mflow，先发起前七行和尾段读取 | 56 | 1 / 0 |
| hidden-state-bfloat16 | 原 pipe8 | 56 | 1 / 0 |
| mlp-intermediate-float32 | 原 pipe8 | 56 | 1 / 0 |

前两例在预分配缓冲区上使用步长 256 的视图。相邻值相距 512 字节，内核直接接收首个有效元素的地址。计时不含分配或转连续的成本。需要连续输出时，须另测完整链路。

## 复现步骤

按[上级说明](../README.md)准备匹配的工具链和一张已分配的健康空闲卡。将以下命令放在该说明复现脚本末尾的 `PY` 和 `AMAX` 两行之间，在同一临时目录、同一环境中运行。先确认 `ASCEND_HOME_PATH` 指向 CANN 9.2.0 安装目录。

```bash
python -B strided/build.py
python -B strided/replay.py
```

- 只核对已有 pipe8 产物时，可单独运行 `python -B strided/build.py /path/to/pipe8 --check-only`。该模式检查五例输入、重建后的 LLVM IR 和末两例复用的设备对象，不调用编译器或设备。
- 常规构建用 `CCEC_REAL` 编译前三例，复用后两例的设备对象，以 `g++` 构建原 AOT 启动器。输出放在临时目录的 `r35-base/`。程序将五例对象与[原始摘要](identity.json)逐一比对，任一不符即停止。
- 默认回放用原清单和随机种子调用 `_amax`，逐项核对 CPU 参考值、输入及输出间隙。若需计时，将第二行改为 `python -B strided/replay.py --time`。五例正反序各跑一遍，每例预热 3 次、采样 15 次，每次刷新 1 GiB。MBU 按逻辑输入与输出字节数、设备净耗时均值和 1.6 TB/s 计算。原 R35 同时交错测试另一变体并做额外边界检查，本入口仅复测对照组。

## 来源

对应 R35 第 2 步全量包 `kit-02.tgz`，SHA-256 为 `03156bb1f94b9d5f820e0032ef58ed685316832aaf964952f39b9cac083f919d`。逐例取原计划的 `base` 项。[identity.json](identity.json) 记录图目录名、原始和改写后 LLVM 的 SHA-256，以及实测设备对象的 SHA-256。原 [mini12.cpp](mini12.cpp) 的 SHA-256 为 `dd309c680fae4082c362c72c775556f533ba926378a4e7abe2dac7339a3988af`。

[measured_trial.py](measured_trial.py) 是归档中 `trial.py` 的逐字节副本，供检查原始交错顺序、特殊值测试和计时逻辑。该脚本依赖原实验目录及未采用的候选，不能独立运行。复验请使用上面的 `replay.py`。`environment.json` 中的 `source_sha256` 对应原脚本，`archive_sha256` 对应实测结果包，`artifact_sha256` 对应按归档重建的本次提交包。本轮已离线核对五个内核的 LLVM IR 及实测设备对象摘要，未重新执行设备编译或上卡计时。
