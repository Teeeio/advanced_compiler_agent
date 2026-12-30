# 在 Ascend 950PR 上复现一个算子

> 要做验收测试或统一复测，请先按[统一测试标准](acceptance/README.md)准备 GPU 对照、精度和性能原始记录。本页的历史命令只辅助定位设备与实现。旧脚本成功退出、Verify 通过或开发计时完成，均不能单独证明验收通过。

[首页](../README.md) · [算子总表](../reports/README.md) · [交付包](../operators/) · [验收口径](../docs/acceptance/)

**本页用于追溯旧环境、检查设备和学习如何复现。** 新提交请先读[分阶段规则](guides/stages.md)。用 `python -B scripts/stages/check.py <算子名> --describe` 核对本轮清单和主指标。只准备提交材料时无需占用设备。

以下用 **DSADenseFwdOp** 演示阅读历史证据，用 **RMSNormFwdOp** 演示单例正确性。实际测试请换成分配给你的算子与卡位。

以下示例从仓库根目录开始。设备命令使用 Linux Bash，每段括号内的目录切换只在当段生效。先记录 `git rev-parse HEAD` 和本地代码改动。本文核对的上游快照为 `95dd4bc`。

## 1. 只读检查交付包

准备 Python 3.10+ 和 PyYAML。以下命令不需要 CANN、NPU 或模型服务。

```bash
python -B scripts/validation/check_manifest.py DSADenseFwdOp
```

[检查器](../scripts/validation/check_manifest.py)核对字段、部分结论的一致性、目录和报告是否存在。即使显示 `PASS`，也要继续看测试内容。例如 DSA 的 [tests 目录](../operators/DSADenseFwdOp/tests/)保存了历史测试说明，不能直接从这个目录重跑所述测试。

[索引生成器](../scripts/validation/generate_index.py)可核对总表与 75 份清单是否一致。以下命令只读。

```bash
python -B scripts/validation/generate_index.py --check
```

对照 [DSA 清单](../operators/DSADenseFwdOp/MANIFEST.yaml)、[逐例时间](../operators/DSADenseFwdOp/perf/perf.json)和[原报告](../operators/DSADenseFwdOp/验收报告.md)。报告记录了 17 例、TileLang 0.1.16、连续计时和事件计时，GPU 逐例对照仍待补。当前 [GPU 清单](../TileOPs/src/tileops/manifest/spec/attention.yaml#L456-L517)展开为 22 例，[昇腾清单](../TileOPs-ascend950/src/tileops/manifest/spec/attention.yaml#L491-L537)以 `DSADecodeWithKVCacheFwdOp` 收录了其中 17 例。另 5 个 `dsv4-flash` 用例需要 `attn_sink`。先记录版本和接口差异，确认适用范围，勿将名称差异直接计为漏测。

## 2. 核对环境并单独试编译

在已激活的独立 Python 环境中加载本站 CANN 环境，确认 `python`、编译器和动态库来自同一套配置。核对[框架工具链锁](../tilelang-mlir-ascend-950/.agents/platforms/toolchains/ascend/toolchain.lock.json)及 [9579 硬件档案](../tilelang-mlir-ascend-950/.agents/platforms/hardware/ascend-950pr-9579.json)。

| 对照项 | 上游历史快照，使用前与当前提交协议核对 |
|---|---|
| 框架站点 | Ascend950PR_9579，28 Cube / 56 Vector，x86_64，Python 3.12.15，CANN 9.2.1 |
| Python 包 | torch 2.13.0+cpu、torch-npu 2.13.0rc1、TileLang 0.1.15 |
| 编译器 | 框架锁记录 C++ 12.3.0，[环境快照](../environment/versions.txt)另记 gcc 11.4.0，分别检查实际路径和版本 |

[随仓 wheel](../environment/wheels/)适配 CPython 3.12、Linux x86_64。ARM 主机需另配相应安装包。[TileOPs 的 CI 配置](../TileOPs-ascend950/docs/ascend950/toolchain.md#L7-L23)面向 ARM64 和 950DT_9582，复现 950PR 时保留各自的环境记录和峰值依据。

```bash
ASCEND_RT_VISIBLE_DEVICES='' python scripts/setup/compile_smoke_npu.py
(
  cd tilelang-mlir-ascend-950 || exit 1
  python .agents/tools/statectl.py platform \
    --hardware ascend-950pr-9579 --toolchain ascend --check-environment
)
```

[编译示例](../scripts/setup/compile_smoke_npu.py)只编译一个小内核。检查退出码及 `COMPILE_OK`，再看[环境检查](../tilelang-mlir-ascend-950/.agents/tools/statectl.py#L1891-L1919)是否通过。两项都不启动算子。若指纹不符，保留差异，查明安装包、编译器和库版本。显式指定硬件可避免自动识别设备。

首次配置机器时请阅读[安装指南](guides/setup.md)。[安装脚本](../scripts/setup/setup.sh)会检查设备并安装依赖。[恢复脚本](../scripts/setup/restore.sh)即使加 `--no-install`，仍会调用[框架配置](../scripts/setup/setup-framework.sh)备份并改写站点锁，尝试 `--probe`。先确认站点授权与虚拟环境，保留原始锁和实际环境之间的差异。

## 3. 取得卡位后再探测设备

先按所在平台的调度规则领取卡位，确认型号、健康状态、独占时段和设备映射。单次 `npu-smi info` 只能反映当时状态。没有卡位时停在第 2 步。已分配设备时，在当前终端设置平台指定的 `ASCEND_RT_VISIBLE_DEVICES`。

```bash
(
  set -e
  export TILEOPS_950PR_CARDS="${ASCEND_RT_VISIBLE_DEVICES:?请先设置已分配的设备映射}"
  export TILEOPS_950PR_VENV="${VIRTUAL_ENV:?请先激活 Python 虚拟环境}"
  cd tilelang-mlir-ascend-950
  source .agents/platforms/toolchains/ascend/env-950pr.sh
  python .agents/tools/statectl.py platform \
    --hardware ascend-950pr-9579 --toolchain ascend --probe
)
```

[环境脚本](../tilelang-mlir-ascend-950/.agents/platforms/toolchains/ascend/env-950pr.sh#L15-L51)会依据 `TILEOPS_950PR_CARDS` 重设可见设备，也会设置编译器和运行库路径。请先核对本站路径。脚本不负责激活虚拟环境。探测通过后，检查返回的设备、核数、`ruleset` 和 `execution`。若与预期不符，暂停设备执行。上述子终端中的设置不会带回父终端。

## 4. 选择实际要验证的实现

### 昇腾后端的单例正确性

确认当前终端仍使用已分配的卡位、正确的 CANN 环境和已安装 [Ascend 后端入口](../TileOPs-ascend950/pyproject.toml#L33-L34)的 Python 环境。平台须已配置[主机设备锁](../TileOPs-ascend950/docs/ascend950/development.md#L66-L77)。[内置守护脚本](../TileOPs-ascend950/scripts/npu_guard.py#L150-L154)仅适配特定单卡映射，其他环境使用经本站审核的 `TILEOPS_NPU_GUARD`。设备占用或锁不可用时等待调度，勿绕过检查。

将 `RUN_OWNER` 设为任务标识，`RUN_DIR` 设为本次新建的绝对路径，目录应尚不存在。[示例用例](../TileOPs-ascend950/src/tileops/manifest/spec/norm.yaml#L20-L22)使用 BF16，输入形状为 1 × 4096。

```bash
(
  cd TileOPs-ascend950 || exit 1
  python scripts/benchmark_ascend.py \
    --owner "${RUN_OWNER:?请指定任务标识}" --run-dir "${RUN_DIR:?请指定新结果目录}" \
    --op RMSNormFwdOp --case-regex '^llama-8b-decode-bfloat16$' --verify-only
)
```

[启动器](../TileOPs-ascend950/scripts/benchmark_ascend.py)从当前工程的 `src` 导入实现。[执行器](../TileOPs-ascend950/benchmarks/ascend/runner.py#L111-L185)要求 TileLang 0.1.15，拒绝未注册的算子和匹配不到用例的筛选条件。核对 `receipt.json` 中的 `status` 和 `result.verify_only`，再看 `results.jsonl` 中的用例 ID 和 `verified` 状态。去掉 `--case-regex` 并更换结果目录可检查该算子的全部昇腾清单用例。单例通过不代表完成 GPU 对照或性能验收。

### Agent 与框架样例

从 [Agent 规范](../tilelang-mlir-ascend-950/AGENTS.md)和[主控流程](../tilelang-mlir-ascend-950/.opencode/agents/tilelang-op-conductor.md)开始。已配置 OpenCode 和模型服务时，在第 3 步的同一环境中运行 `opencode`，选择 `tilelang-op-conductor`。告知它 GPU 源目录、目标算子、清单版本、卡位与允许执行的阶段。续跑已有任务时使用 `python .agents/tools/statectl.py platform --task-dir "$TASK_DIR"` 读取保存的平台选择。

若只想测试框架自带的 [PagedKVCacheWrite 样例](../tilelang-mlir-ascend-950/examples/TileOPs/tests/ops/test_paged_kv_cache_write.py)，在有卡位的框架环境中，从仓库根目录执行下面的命令。此命令直接使用设备，不经过上一节的主机锁启动器。

```bash
(
  cd tilelang-mlir-ascend-950/examples/TileOPs || exit 1
  python -m pytest tests/ops/test_paged_kv_cache_write.py -m smoke -q
)
```

[框架集成](../tilelang-mlir-ascend-950/.agents/platforms/toolchains/ascend/workflow.md#L41-L53)写入 `examples/TileOPs`。复测时核对实际导入的内核路径与提交版本，[昇腾后端](../TileOPs-ascend950/src/tileops/kernels/ascend/)和[交付快照](../operators/)需要分别确认。

## 5. 保存可复核的验收证据

| 目的 | 如何取数 | 看哪些证据 |
|---|---|---|
| [正确性](../docs/acceptance/correctness.md)与[精度](../docs/acceptance/precision.md) | 完整测试，并用相同输入、形状和 dtype 逐例对照 GPU。精度跑 3 次取最差值 | 每例的误差、阈值、通过或跳过原因。阈值待定时保留待核状态 |
| [框架调优](../tilelang-mlir-ascend-950/.agents/platforms/toolchains/ascend/workflow.md#L33-L39) | 同用例先验精度，再交错比较基线与候选，使用内核级 Task Duration（µs） | 保存任务目录、`perf_records.jsonl` 和原始采样路径 |
| [昇腾后端计时](../TileOPs-ascend950/benchmarks/ascend/timing.py) | 单例命令改用新目录，将 `--verify-only` 替换为 `--clock-config "$CLOCK_CONFIG"`。需有已验证的锁频和恢复配置 | `ascend950-profiler-locked-v1` 预热 3 次，独立采样 15 次，取设备执行时间区间并集的算术平均值（ms）。保留原始轨迹、频率回读、成功回执和 `verify_only=false` |
| [交付性能](../docs/acceptance/performance.md) | 每个数据点至少测 3 次取中位数，同时保留原值和波动范围 | 逐例记录 MFU、MBU、峰值依据、时间单位和计时协议。跨协议结果分列，不能替换或混算 |

上表的交付性能和[旧分类线](../docs/acceptance/metrics.md)用于还原历史报告。旧资料曾统一按 MFU 逐例检查，且存在严格大于和大于等于两种写法。新提交按[当前规则](guides/stages.md)区分访存型 MBU 和计算受限型 MFU，完整用例等权平均。开发验证与正式验收分开记录，豁免另附评估报告与持平证据。

新结果按[提交指南](../CONTRIBUTING.md)保存到 `operators/<算子名>/submission/`。旧的 `experiments/` 与[按日归档](../reports/runs/)只供追溯。

### 使用批量入口前

原始交付中只有一部分算子提供可执行的 `precision/run.sh` 和 `perf/run.sh`。先检查目标算子下脚本的设备选择、依赖、命令行和写入路径。部分历史脚本会选择固定设备或回写本地结果。在隔离工作副本中使用[批量脚本](../scripts/validation/run_all.sh)，确认脚本遵守分配的卡位，逐项核对通过、失败、跳过和未执行范围。运行日志保存在 `reports/local/`，不会自动更新原始档案。
