# 从 Agent PR 到复验证据

[两轮实测及原始样本](../../reports/verification/910b2c-pilot/README.md) · [台账本地运行](ledger/README.md) · [原有完整实验提交](../../CONTRIBUTING.md)

批量筛选另见[多批双种子复验](../../reports/verification/910b2c-study/README.md)和[受信任脚本的准入步骤](study/README.md)。普通成员提交与维护者固定的批次分开管理。批次中的新增算子不会自动开放任意 PR 代码执行权限。

## 提交人

这条通道适用于申请独立复验。已有全用例实测报告时，仍按贡献指南提交完整实验。复验任务不会覆盖原交付。

1. 基于本 Fork 的 `team`，开 `feat/op-<算子名>-<简述>`。只在 `operators/<算子名>/experiments/<实验ID>/` 新增下列三个文件。使用 UTF-8、LF、结尾换行。实验 ID 用英文字母、数字、下划线或连字符。
2. `candidate.py` 的 `build()` 按顺序返回基线和候选可调用对象。两者均接收 `x,y` 并返回输出。输入、参考、容差、计时和结果接收均由服务端控制。
3. `request.json` 填 `op`、`case`、`device`、`protocol`、`sha256`。后者为提交中 candidate.py 的完整文件摘要。设备为 `Ascend910B2C`，协议为 `event-abba-v1`。`experience.yaml` 采用 YAML 的 JSON 子集，包含 `status=pending_validation` 以及非空的 `hypothesis`、`action`、`scope`、`observation`、`risks`、`next_test`。服务不执行经验文字。
4. 提交后，从受信任的工具目录检查提交范围和源码。例 `python scripts/verification/check_request.py AddFwdOp --base origin/team --head HEAD`。向 `Teeeio/advanced_compiler_agent:team` 提交非草稿 PR。代码摘要不在[可信目录](catalog.json)时会阻塞。由维护者独立审查实现和单一变量，再更新运行端目录，候选 PR 无权修改准入条件。
5. 在台账「复验队列」查看 PR、提交、设备、CPU 对照、原始样本、中位数和事实。已打开页面点「同步记录」获取最新结果。更新提交会替代原版本。关闭且未合并会撤销当前事实。合入 team 后保留与合并头提交完全一致的证据。

| 示例 | 试点用例 | 复验范围 |
|---|---|---|
| [Add](https://github.com/Teeeio/advanced_compiler_agent/pull/3/files) | hidden-state-prefill-fp32 | TileLang 两个 UB 分块，台账的 fp32 对应原始 float32 |
| [RMSNorm](https://github.com/Teeeio/advanced_compiler_agent/pull/4/files) | llama-8b-decode-bfloat16 | PyTorch 与 torch_npu 原生融合 |
| [MinP](https://github.com/Teeeio/advanced_compiler_agent/pull/5/files) | llama-8b-b1-bfloat16 | PyTorch 两种掩码写入 |

## 维护者

使用 Linux 用户级 systemd、Python 3.11+ 和 Node.js 18+。控制端不运行 PR 代码，也不需要 NPU。仅使用受信任的工具副本。以已有台账为例，服务的 `LEDGER_HOME` 须和以下状态目录一致。已有部署只更新程序文件，保留访问码、业务快照和历史记录。

```bash
cd scripts/verification
umask 077
app="$HOME/.local/share/tilelang-ledger"
state="$HOME/.local/state/tilelang-ledger"
mkdir -p "$app/verification" "$state/inbox" "$HOME/.config/systemd/user"
cp pilot.py runner.py client.py catalog.json "$app/verification/"
mkdir -p "$app/verification/study"
# 无在途任务时升级。旧研究任务只能使用已审核版本的原始执行器。
old="$app/verification/study/experiment.py"
if [ -f "$old" ] && ! cmp -s "$old" study/experiment.py; then
  mkdir -p "$app/verification/study/versions"
  sha=$(sha256sum "$old" | cut -d' ' -f1)
  cp "$old" "$app/verification/study/versions/$sha.py"
fi
# 从已审核的检出版本生成控制端所需模块清单，按受信任的依赖表复制。
python3 -B - "$app/verification/study" <<'PY'
from study import control
import shutil, sys
for name in ["control", *control.sources(control.PROFILE | control.EXTRA)]:
    shutil.copyfile(control.HERE / (name + ".py"), sys.argv[1] + "/" + name + ".py")
PY
mkdir -p "$app/data"
cp ledger/data/{reference,aliases,diagnostics}.json "$app/data/"
cp ledger/{server.cjs,index.html,app.js,style.css} "$app/"
cp tilelang-verification.{service,timer,path} "$HOME/.config/systemd/user/"
if [ ! -e "$state/trusted.json" ]; then
  printf '%s\n' '{"authors":[],"methods":{}}' > "$state/trusted.json"
fi
```

在私有 `trusted.json` 的 `authors` 填已授权成员的 GitHub 数字 ID。默认不信任任何人。`methods` 是维护者审核过的单一改动标识到方法说明的映射。新的方法不允许由 PR 自行声明生效。需要台账已有有效的 HTTPS 入口，转发 `/api/snapshot` 和 `/api/verification/{claim,finish}`。不要公开状态目录或配置文件。

```bash
systemctl --user daemon-reload
systemctl --user restart tilelang-ledger.service
systemctl --user enable --now tilelang-verification.timer tilelang-verification.path
journalctl --user -u tilelang-verification.service -n 12
```

每 3 分钟读取一次公开 PR，当前最多支持 100 个未关闭 PR。超限或请求失败中止本轮，保留原快照。只接收同仓、已授权、指定分支的完整新增文件。按 PR、提交、用例、协议去重。新建任务先比对 Git blob 和目录 SHA-256，再核对 PR 的当前提交。工作节点仅加载通过审核的代码。摘要匹配不等同于隔离执行，不能用于陌生贡献者任意 Python。

### 分配空闲卡

已通过的实现需要独立确认时，按[同源码复测](study/README.md#复测相同实现)设置 `repeat`。台账的复验证据及 CSV 会展示计时后校验、执行器摘要、前次任务和两次选型。未复测的旧记录保持原口径。

每个研究目标单独保存为 `$state/study-target-pr<编号>.json`，包含 `pr`、完整提交 `head`、`modules` 和 `hashes`。从审核过的提交用 `study.control.hashes(modules)` 生成摘要，覆盖执行器和实际依赖。控制端不接受 PR 自报的摘要。旧执行器若缺失，先从该任务的原审核版本恢复 `study/versions/<sha256>.py` 并核对摘要，再恢复领取。不要把任务改绑到当前版本。

每次领取只包含同一执行器版本、同一分组的排队项。[控制器](study/control.py)中的 `LONG_GROUPS` 将大规格按时间和内存拆开，`LEASE_LIMIT` 进一步限制单批数量。变长 MLA 反向和 Kimi 共享专家每批一例。等待上一批完成并入账后再签发下一批。准备脚本不会提前领取设备。

- 按量容器使用单批模式。在控制端执行 `python3 "$app/verification/pilot.py" --prepare "$LEDGER_HTTPS_URL"`。有排队任务时生成 `$state/worker.py`。基础复验券有效期为 15 分钟，双种子研究券为 30 分钟，均从签发起算。不得提交、打印或分享。仅传入已授权的私有单卡容器，核对文件摘要后在独立目录执行 `python3 -u worker.py`，按剩余有效期为运行设置超时并留足回传时间。程序核对健康与空闲、领取、校验、复验并回传。回传中断先确认收件情况，仅在仍处于已领取状态且凭证有效时用 `python3 worker.py --finish` 重传当前目录的原始结果。不要重跑已收件的任务。最后一批回传后及时关机并核实平台状态。
- 已分配且常驻的专用单卡服务器可在 `trusted.json` 额外设置 `"idle_worker":{"host":"已登记的SSH别名","endpoint":"台账HTTPS根地址"}`。控制端须已有该主机的免密授权和已核对的主机指纹。轮询仅在排队、无在途批次且设备报告单张健康空闲 910B2C 时派发，工作端领取前再检查。未知状态不执行。这个入口用模拟 SSH 测过，当前部署未绑定常驻 NPU。不得指向共用多卡主机。两种方式都不会自动购买算力或开关云容器。

### 发布和查询

工作端仅获一次性批次权限，没有台账或 GitHub 的读写凭据。回传先按任务集合、版本、摘要和设备核对，落到私有收件箱。文件变化触发服务复查 PR，校验版本、计时和精度，再原子更新 `verification.json`，原始结果存入 `archive/`。原有 `records.jsonl` 独立保留。停用新任务可停止 `tilelang-verification.timer` 和 `tilelang-verification.path`。

归档时保留每批设备原始 `pilot-results.json` 的 SHA-256。用 `python3 study/report.py --raw 原始结果.json --snapshot verification.json --output 新目录` 重放判定。合并同一提交的多批结果前，核对每批设备、环境、任务 ID 和摘要，排除重复和缺失。合并文件的摘要不能替代单批摘要。单次参考对照、错误诊断和未入账的模拟结果不得写入经验库。

- 事实记录包含回退。在指定设备、算子和用例下可查，说明具体输入、协议和单次观测。CPU 未通过、采样异常、过期和被替代的结果不会发布。
- 只有维护者在可信目录中绑定相同单变量改动、至少两个不同算子或用例独立通过、版本已知且六对样本均更快时，才发布带任务证据的方法。同一用例改提交号不增加独立任务数。未知 CANN 只保留观测。
- 行为规则须人工批准。正式 950PR 达标与豁免仍由项目负责人决定。服务不合并 PR。
- 在受信任的工具目录使用下面的命令。远程机器上的 Agent 需要通过受控方式获得最新发布快照。严禁以 PR 附带的 JSON 代替正式快照。

```bash
python3 ../../tilelang-mlir-ascend-950/.agents/tools/kb_search.py \
  --verified-file "$state/verification.json" --device Ascend910B2C \
  --operator AddFwdOp --case hidden-state-prefill-fp32
python3 test_pilot.py
node --test ledger/test/api.test.cjs
```
