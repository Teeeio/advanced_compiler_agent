# Triton + OpenTile 开发环境

[首页](../../README.md) · [交给 Agent 的任务卡](agent-task.md#准备-triton--opentile-环境) · [提交示例](examples.md)

在 **Linux 开发机** 的仓库根目录运行下列命令。只整理进度或提交已有结果时，无需安装工具链。提交字段 `route=OpenTileIR` 记录实现路线，不会自动切换编译器。

| 现在的情况 | 从哪里开始 |
|---|---|
| 已有组内环境 | 激活对应 Python 和 CANN，执行第 1 步。通过就跳到第 3 步 |
| HiDevLab 访问 GitHub 超时、返回 400 或缺少 `patch` | 走[离线安装](#离线安装)，不用把 GitHub 凭据复制到开发机 |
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

两种方式都需要兼容的驱动、CANN（含 `ccec`）、Python 3.10+ 和开发头文件、pip、匹配的 torch / torch-npu、Git 和 C++17 编译器。开发参考组合为 CANN 9.2.0、Python 3.12.9、torch 2.13.0+cpu、torch-npu 2.13.0rc1。按站点确认实际版本，勿自行换驱动。

### 离线安装

适用于 HiDevLab 的 **950PR、x86_64、openEuler 24.03 LTS-SP4**。镜像名称只能用于初选，先用 `uname -m` 和 `cat /etc/os-release` 实查。需要 `rpmkeys` 和 `rpm2archive`。本流程复用预编译的 LLVM，在目标机从源码构建 Triton、Converter 和 OpenTileAS。

1. 能访问 GitHub 的电脑上，按下面的命令新拉一份公开代码。已有完整仓库的开发机跳过这一步。把生成的 `team-entry.tar.gz` 和 `team-entry.commit` 传到开发机个人目录。归档只含环境和检查入口，不包含 Git 历史，正式提交仍在 Git 工作副本完成。

```bash
git clone -c core.autocrlf=false --depth 1 --single-branch --branch team --filter=blob:none --sparse https://github.com/Teeeio/advanced_compiler_agent.git team-entry
git -C team-entry sparse-checkout set scripts/setup/opentile scripts/stages docs/guides operators/DeltaNetRecurrentFwdOp/submission/candidate
git -C team-entry rev-parse HEAD > team-entry.commit
git -C team-entry archive -o ../team-entry.tar.gz HEAD AGENTS.md README.md scripts/setup/opentile scripts/stages docs/guides operators/DeltaNetRecurrentFwdOp/submission/candidate
```

2. 已获三仓读取权限的成员向维护者领取匹配的离线开发包。将以下四个文件放在同一私人目录。先通过组内可信渠道核对来源和清单，安装会执行包内构建脚本。缺包时先补齐，无需开卡等待。

| 文件 | 用途 |
|---|---|
| `SHA256SUMS` | 核对以下三个文件 |
| `ot-src.tar.xz` | 对应版本源码、构建脚本、CMake / Ninja / pybind11 和 `revisions.txt` |
| `llvm-f6ded0be-ubuntu-x64-ot.tar.xz` | 匹配的 LLVM 工具及静态库 |
| `rpms.tar` | 配套开发头文件和链接库，仅在安装目录解包 |

3. 在开发机加载 Python 和 CANN。示例从存放公开归档的目录开始，私有依赖放在其同级子目录 `ot-deps`。已有 Git 工作副本可直接进入仓库，跳过解包。

```bash
export OT_OFFLINE_DIR="$PWD/ot-deps"
export OT_HOME="$HOME/ot-950-dev"
mkdir team-entry && tar xzf team-entry.tar.gz -C team-entry
cd team-entry
ot=scripts/setup/opentile/ot.sh
OT_OPT=-O0 OT_JOBS=4 bash "$ot" install
cat "$OT_HOME/revisions.txt"
```

成功后接第 3 步。新终端重新加载原 Python 和 CANN，导出相同的 `OT_HOME` 即可执行 `check`、`smoke` 或 `run`。切回联网安装前执行 `unset OT_OFFLINE_DIR`，选用全新目录。

### 联网安装

另需 CMake 3.20+、Make 和 patch。确认当前开发机可以直接访问镜像和上游源。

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

### 可选实验：一维连续块 DMA

`OT_DMA_1D` 默认关闭。评估 [一维连续块 DMA 补丁](../../scripts/setup/opentile/contiguous-1d.patch) 时，开启组和关闭组使用相同的编译器源码。补丁改进有符号标量 `maxsi` 的范围推导，让编译器能证明整块地址连续且不会发生 i32 回绕时复用已有 DMA 路径。

**联网安装**：按上面的联网步骤配置 `OT_GIT_BASE`，并固定下列版本。OpenTileIR 跟随各父仓记录的子模块提交。

```bash
unset OT_OFFLINE_DIR
export OT_AS_REF=7b100c8bf76c72859caeedc47201889d273f00dc
export OT_CONVERTER_REF=940c611c1d1a361ab888a39034c8dd580d21ee71
```

**离线安装**：向维护者领取同一套开发包，按 `SHA256SUMS` 校验源码包、LLVM 包和 RPM 包。新源码包的 `revisions.txt` 应包含 OpenTileAS `7b100c8b`、OpenTileConverter `940c611c` 和 LLVM `f6ded0be`。含 OpenTileAS `999069b7` 的旧源码包无法应用此补丁，开启前请更换源码包及配套清单。将 `OT_OFFLINE_DIR` 指向校验后的包目录。

准备好一种安装方式后，分别指定两个新目录，保留各自的编译缓存。

```bash
ot=scripts/setup/opentile/ot.sh
OT_HOME="$HOME/ot-base" bash "$ot" install
OT_HOME="$HOME/ot-dma" OT_DMA_1D=1 bash "$ot" install
diff -u "$HOME/ot-base/revisions.txt" "$HOME/ot-dma/revisions.txt"  # 预期仅增加补丁记录
```

只在安装时传入开关。若补丁已存在或源码不匹配，安装会停止。对照前核实原始源码没有叠加算子自己的补丁。后续用 `export OT_HOME="$HOME/ot-dma"` 试跑，切回 `export OT_HOME="$HOME/ot-base"` 即可回退。保持同卡、同用例、同计时协议，核对正确性和实际调用路径，库分派结果单列。

先用实际构建的两份 `tile-opt` 跑 i32 地址回绕编译回归。会回绕的完整块须保留逐 lane 地址计算，已证明连续的块应保留步长为 1 的搬运。此检查只编译 IR。以下以离线目录结构为例，联网安装时传入两份对应的 `tile-opt`，并使用同一 LLVM 版本的 `FileCheck`。

```bash
FILECHECK="$HOME/ot-base/llvm-f6ded0be-ubuntu-x64/bin/FileCheck" \
  bash scripts/setup/opentile/check-contiguous-1d.sh \
  "$HOME/ot-base/build/as/bin/tile-opt" "$HOME/ot-dma/build/as/bin/tile-opt"
```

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
