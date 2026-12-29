# Triton + OpenTile 开发环境

[首页](../../README.md) · [交给 Agent 的任务卡](agent-task.md#准备-triton--opentile-环境) · [提交示例](examples.md)

在 **Linux 开发机** 的仓库根目录运行下列命令。只整理进度或提交已有结果时，无需安装工具链。提交字段 `route=OpenTileIR` 记录实现路线，不会自动切换编译器。

| 现在的情况 | 从哪里开始 |
|---|---|
| 已有组内环境 | 激活对应 Python 和 CANN，执行第 1 步。通过就跳到第 3 步 |
| 只有普通 Triton 或刚拿到机器 | 先检查缺项，再按第 2 步在个人目录安装 |
| 暂时没有卡 | 可以完成前两步。保留检查结果，等分到卡后再测 |

## 1. 检查已有环境

先按站点说明加载 CANN 的 `set_env.sh`。如果组内提供了现成的 OpenTile 环境脚本，也在当前终端加载。下文的 `ot` 只在当前终端生效。

```bash
ot=scripts/setup/opentile/ot.sh
bash "$ot" check
```

检查会显示解释器、Torch 版本、Triton 实际路径、编译工具和目标。看到 `OT_HOST_CHECK_PASS` 表示能加载 OpenTile 扩展，目标为 `opentile_ascend / Ascend950PR_9579`。这里指定的是编译目标，还没有检测物理卡或执行内核。

## 2. 没有环境时再安装

**先确认权限和资源。** 需要能读 OpenTileAS、OpenTileConverter 和 OpenTileIR 三个仓库。组内镜像先接受邀请，Git 使用已有授权。公开项目仅提供脚本，私有依赖留在个人工作区。没有权限时联系维护者，无需把令牌写进地址。

开发机应已有兼容的驱动、CANN（含 `ccec`）、Python 3.10+ 和开发头文件、pip、匹配的 torch / torch-npu、Git、CMake 3.20+、Make、patch、C++17 编译器。开发参考组合为 CANN 9.2.0、Python 3.12.9、torch 2.13.0+cpu、torch-npu 2.13.0rc1。按站点确认实际版本，勿自行换驱动。

首次会从源码编译 LLVM，先确认磁盘、内存和构建时段，尽量在同架构 CPU 环境完成。还需访问上游 LLVM、Triton、Python 构建依赖和 Converter 指定的 LLVM 包。已准备匹配的预编译 LLVM 时，可按 Converter 说明设置 `LLVM_SYSPATH`，它仅替代 Converter 的下载。

```bash
ot=scripts/setup/opentile/ot.sh
export OT_HOME="$HOME/ot-950-dev"          # 绝对路径，仓库外，尚不存在
read -rp '组内镜像前缀（如 https://github.com/组织名）: ' OT_GIT_BASE
export OT_GIT_BASE
OT_JOBS=4 bash "$ot" install
cat "$OT_HOME/revisions.txt"
```

安装只在新目录调用上游构建脚本。OpenTileAS 的构建会重置自己克隆的子模块，切勿在有改动的旧目录直接执行。两仓各自按 Git 记录的版本拉取 OpenTileIR，**不要统一切到 main**。默认使用两个父仓各自的 `main`，复现实验可事先设置 `OT_AS_REF` 和 `OT_CONVERTER_REF` 为对应提交的完整 SHA。安装结束自动执行第 1 步。

Converter 安装到 `$OT_HOME/python`，不替换原有 Triton。新终端重新激活同一 Python 和 CANN，设置 `ot`、`OT_HOME` 后直接 `bash "$ot" check`。若使用外部已激活环境，先 `unset OT_HOME`。构建失败时保留日志和目录排查，不要覆盖已有目录。

## 3. 在获分配的 950PR 上试跑

确认预约时段、卡健康和设备映射。脚本保留现有可见设备设置，不选卡。以下示例仅适用于已授权使用**逻辑卡 0** 的情况。

```bash
bash "$ot" smoke 0
```

常规编译路径会用临时缓存重新编译向量加法，核对真实设备、全部 4,096 个结果，以及 `ttir → opentile → opentileir → npubin` 产物。看到 **`OT_NPU_ADD_PASS`** 才表示本次最小测试已在卡上通过。测试不计时，不计入 75 个算子的正确性或性能成绩。

## 4. 切到自己的算子

以 [DeltaNetRecurrentFwdOp](../../operators/DeltaNetRecurrentFwdOp/submission/candidate/) 为例。先看该版本的 `README.md` 和 `OPENTILE_COMPILER.md`。部分候选依赖额外的编译器改动，通用安装不会代为应用。核对版本后再运行自己的开发脚本。

```bash
python -B scripts/stages/check.py DeltaNetRecurrentFwdOp --describe
candidate=operators/DeltaNetRecurrentFwdOp/submission/candidate
PYTHONPATH="$candidate${PYTHONPATH:+:$PYTHONPATH}" bash "$ot" run python -B -c \
  'import opentile_runner as r; print(r.__file__)'
```

核对打印路径指向本算子的 `candidate`。一次只放一个候选目录，避免加载同名模块。用 `bash "$ot" run python 你的开发脚本.py` 复用工具链，`run` 原样执行命令，设备选择由开发脚本负责。先验证一个官方 `case_id` 的全部输出，再扩大覆盖。更换编译器后使用新缓存。正式复验另按[复现指南](../reproduce.md)核对预约、实际加载路径、锁频和计时口径。

| 遇到的问题 | 先检查 |
|---|---|
| 拉取时出现 403 或 Repository not found | 确认已接受三个邀请，镜像前缀不含仓库名，当前 Git 身份有读取权限 |
| 找不到 `ccec` 或 `tile-opt` | 分别检查 CANN 环境脚本和 OpenTileAS 的构建目录 |
| 缺少 OpenTile 扩展或 `open-tile-ir-opt` | 对照打印的 Triton 路径，检查 Converter 是否构建完整，避免加载普通 Triton |
| 主机检查通过，设备测试失败 | 核对逻辑卡映射、实际型号、驱动和运行时。关闭仅导出、解释执行和延迟 JIT 模式后再测 |
| 最小测试通过，自己的算子失败 | 检查候选依赖、编译器版本和缓存，保留第一条编译错误，不借用其他路线的结果 |

CI 只验证离线入口和依赖选择。真实构建及上卡结果以本机日志为准。只提交获准公开的算子材料，勿上传私有源码、补丁、凭据、机器路径或完整环境日志。
