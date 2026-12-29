# 安装 Ascend 950PR 开发环境

[首页](../../README.md) · [复现指南](../reproduce.md) · [安装脚本](../../scripts/setup/) · [环境快照](../../environment/)

**Triton + OpenTile 调优请走[专用环境入口](opentile.md)**。以下原站点还原脚本不负责安装 OpenTileAS 和 OpenTileConverter。

**查看任务或自检提交包只需 Git 和 Python 3.10+。** 先看[上手指南](quickstart.md)。下列脚本用于还原原站点和调试昇腾后端，适用于已安装驱动和 CANN 的 Linux 开发机。所有命令从仓库根目录用 Bash 执行。

新提交须先按[分阶段规则](stages.md)核对设备、工具链和计时协议。这里的 CANN 9.2.1 是原站点快照。不要把原站点锁当作本轮实测记录，也不要在共享环境中为匹配旧快照而擅自改动驱动或工具链。

## 选择入口

| 目标 | 使用入口 | 会发生什么 |
|---|---|---|
| 只看恢复选项 | `bash scripts/setup/restore.sh --help` | 仅输出帮助 |
| 新建 Python 环境 | [setup.sh](../../scripts/setup/setup.sh) | 查询板卡、安装依赖并试编译，不启动内核 |
| 复用已有 Python 环境 | `bash scripts/setup/setup.sh --no-install` | 跳过安装，仍查询板卡并试编译 |
| 在已分配的设备上完整恢复 | [restore.sh](../../scripts/setup/restore.sh) | 依次安装、试编译、改写工具链锁、探测设备、对比指纹 |
| 单独重建站点锁 | [setup-framework.sh](../../scripts/setup/setup-framework.sh) | 备份原锁，写入当前环境指纹，执行 `statectl platform --probe` |

## 准备环境

1. 查看[版本记录](../../environment/versions.txt)、[Python 包记录](../../environment/requirements-freeze.txt)和[站点锁](../../tilelang-mlir-ascend-950/.agents/platforms/toolchains/ascend/toolchain.lock.json)。目标是 Ascend950PR_9579。原站点使用 CANN 9.2.1、Python 3.12、torch 2.13.0+cpu、torch-npu 2.13.0rc1、TileLang 0.1.15。
2. 确认 `python3` 支持创建虚拟环境，且 `npu-smi` 可用。[随仓 torch-npu wheel](../../environment/wheels/)适用于 CPython 3.12、Linux x86_64。ARM 主机需另备匹配的 wheel。安装脚本会访问 Python 包索引。
3. 加载本站 CANN 环境。非默认路径可用 `CANN_ROOT` 指定安装目录。运行设备探测或内核前，先向所在平台申请卡位，按平台分配设置 `ASCEND_RT_VISIBLE_DEVICES`，并核对实际设备映射。脚本不预约卡位。

默认工作目录是仓库根，虚拟环境位于 `venv-ascend950/`。若要复用旧环境，先把 `WORK` 或 `VENV` 设为现有目录的绝对路径。`WORK` 决定默认虚拟环境和编译缓存的位置，脚本仍从本仓库读取依赖和源码。

```bash
export WORK="${WORK:-$PWD}"
export VENV="${VENV:-$WORK/venv-ascend950}"
export PY="$VENV/bin/python"
export TILEOPS_950PR_VENV="$VENV"
```

## 安装或恢复

**按需选一条路径。** 只需搭好 Python 环境时执行下列命令。

```bash
bash scripts/setup/setup.sh
```

脚本在子进程中激活虚拟环境。确认日志中出现 `COMPILE_OK`，再在当前终端激活它。若安装回退到其他 torch 包，核对实际版本。需要单独复查编译时运行[编译示例](../../scripts/setup/compile_smoke_npu.py)。

```bash
source "$VENV/bin/activate"
ASCEND_RT_VISIBLE_DEVICES='' python scripts/setup/compile_smoke_npu.py
```

**已有卡位且需要完整恢复时**，可直接执行下列命令。它会覆盖工作树中的站点锁。已有验证环境时，先保留原锁和版本记录。

```bash
(
  : "${ASCEND_RT_VISIBLE_DEVICES:?请先设置已分配的设备映射}"
  bash scripts/setup/restore.sh
)
```

- `restore.sh --no-install` 仅跳过包安装，仍会写锁并探测设备。已完成安装且只需重建站点锁时，可改用 `bash scripts/setup/setup-framework.sh`。
- `restore.sh --submodules` 还会联网拉取框架的第三方源码。只在准备从源码构建时使用。
- 试编译、写锁或探测命令返回非零时，恢复流程会中止。请按[复现指南](../reproduce.md)核对工具链、设备型号和实测结果。编译成功仅证明示例能生成设备代码。
- 设备映射为空时，安装和指纹脚本跳过板卡查询，恢复、框架探测和诊断入口会停止。诊断选择映射后的首个逻辑设备。执行前确认分配和映射，`npu-smi` 查询的板卡索引可能与进程内逻辑设备号不同。

## 复核与排查

| 现象 | 核对步骤 |
|---|---|
| 指纹不一致 | 在目标环境执行 `bash scripts/setup/env-fingerprint.sh`，与[历史指纹](../../environment/env-manifest.json)对比。摘要只覆盖包版本和所采集文件，还要核对 Python、编译器和设备。输出含本机信息，分享前请脱敏。 |
| 需要进一步排查板卡或包源 | [diagnose.sh](../../scripts/setup/diagnose.sh)会初始化 ACL、选择设备，并联网查询 pip 包索引。确认卡位和网络权限后再用。 |
| 找不到 Agent | OpenCode 需单独安装和配置。进入 [框架目录](../../tilelang-mlir-ascend-950/)再启动，选择 `tilelang-op-conductor`。[configure-deepseek.sh](../../scripts/setup/configure-deepseek.sh)仅用于 AtomCode，会修改用户配置。 |
| 分不清要测的代码 | [TileOPs](../../TileOPs/)保存 GPU 参考实现，[TileOPs-ascend950](../../TileOPs-ascend950/)保存昇腾后端，框架还有独立的[样例工程](../../tilelang-mlir-ascend-950/examples/TileOPs/)。先核对实际导入路径。 |

历史[资源说明](../../archive/docs/ASSETS.md)、[迁移计划](../../archive/ascend950-eval/)与 [GPU 镜像](../../archive/gpu_mirror_950pr/)已归档。当前操作以本指南和[复现指南](../reproduce.md)为准。
