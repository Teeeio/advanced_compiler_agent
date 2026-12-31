# RoPE 旧 7 例开发复测

本目录是 RoPEFwdOp 的独立开发配置。旧用例、实现和计时脚本固定到 [Round 11 的 PR #124](https://github.com/Teeeio/advanced_compiler_agent/pull/124) 的提交 `8b5d15d1`。用例按该轮实际执行的版本来取，包含 Llama 3、GPT-J 和 Phi-2 的位置、Q/K 输入和数据类型。

两次历史记录分别为 **94.464%** 和 **95.819%**，各有 7 例、每例 5 次计时，各有 4 例达到 90%。这些记录用作旧接口开发基线。当前团队仓的昇腾 7 例则依旧记录为 [61.074% 的开发实测](https://github.com/Teeeio/advanced_compiler_agent/pull/146)，正式验收的用例和计时按项目统一确认后的版本执行。

## 离线核对

```text
python -B -X utf8 prepare.py
```

在本目录运行。脚本用随附的代码和两份原始 JSON，核对用例顺序、输入的声明字节数、逐例 5 次样本的中位数、MBU 和汇总。`profile.json` 记录固定提交、逐例输入参数和文件摘要。如果手头的 Git 仓库已包含 `8b5d15d1`，也可以通过 `--from-git <仓库路径>` 核对固定版本。

## 复测

在授权、健康、空闲的 950PR 上使用与旧记录相符的环境，并确保获准的卡是当前进程的逻辑卡 0。进入本目录，为每轮建立独立的输出目录和标签，保留设备和工具链信息。先验证正确性，再跑全部 7 例。

```bash
python candidate/RoPEFwdOp.py --level all
mkdir -p runs
mkdir runs/round11-recheck-01 && python experiments/measure_all.py --module candidate/RoPEFwdOp.py --reps 5 --out-root runs/round11-recheck-01/profile --tag round11_recheck_01 --json runs/round11-recheck-01/results.json
```

每例的计时取 `msopprof` 的 `Task Duration`，5 次取中位数，逐例 MBU 等权平均。核对每份 profiler 输出确实对应一次算子调用，并保存原始记录。旧候选使用 Q/K、位置和频率表接口。测新实现前先核对接口和输出覆盖。
