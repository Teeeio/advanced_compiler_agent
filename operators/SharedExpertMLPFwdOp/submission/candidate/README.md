# SharedExpertMLPFwdOp · AscendNPU-IR R11

原作者为 xiaolv-667，沿用清单署名 lvpanhao。S1 迁移，六例待复验。

- [R11 源码](https://github.com/xiaolv-667/advanced_compiler_agent/blob/ef57153f655712fd1d58fb8b7179278de51837c2/03-算子交付/SharedExpertMLPFwdOp/kernel/moe/shared_expert_mlp/shared_expert_mlp_kernel/perf_opt/SharedExpertMLPFwdOp.py) 原样保存在 `benchmarks/SharedExpertMLPFwdOp.py`，SHA-256 为 `11d5443d55a622348cf51be69758192b27ac2110ad35ccf0d77b45224ba4f7c6`。
- `benchmarks/shared_expert_r11.py` 是新增的测试入口。官方 runner 通过 `--implementation-factory` 加载 `shared-r11`，同时保留默认 `tileops` 对照。提交包指纹包含两个 Python 文件。
- [旧实验和限制](../experience.md) 中的六例数据只供追溯。原内核自测在下投影前对激活结果做类型转换，当前官方参考用 FP32 算到末尾再转换，需要重新验证。

## 在授权环境复验

使用干净的临时检出目录，在仓库根目录运行。核对 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15、Python 3.12.9、torch 2.13.0+cpu、torch_npu 2.13.0.rc1 和站点独占配置。只在隔离的测试副本中复制下面两个文件，以便 runner 加载并记录指纹。

```bash
set -eu
op=SharedExpertMLPFwdOp
dir="operators/$op/submission"
python -B scripts/stages/check.py "$op"
artifact=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["candidate_sha256"])' "$dir/submission.json")
cp "$dir"/candidate/benchmarks/*.py TileOPs-ascend950/benchmarks/
run=$(mktemp -d)
runner=(python -B TileOPs-ascend950/scripts/benchmark_ascend.py --op "$op" --owner "$(id -un)"
        --implementation-factory benchmarks.shared_expert_r11:implementations)
"${runner[@]}" --run-dir "$run/verify" --verify-only
```

先确认 Verify 六例全部通过，检查 `sources.json` 中两个文件的指纹以及每例记录中的 `shared-r11` 标签。保留运行目录。在同一终端设置站点提供的 `CLOCK_CONFIG` 路径后再计时。

```bash
"${runner[@]}" --run-dir "$run/measure" --clock-config "${CLOCK_CONFIG:?}"
python -B scripts/stages/import_run.py "$op" "$run/measure" --tag shared-r11 --artifact-sha256 "$artifact"
```

按官方协议冲刷 1 GiB，预热 3 次、采样 15 次，使用设备忙碌区间并集的平均耗时。导入后按证据更新阶段与经验，重新执行 `--seal` 和自检。仅提交本算子的 `submission/`，保留公共基准和原交付目录。
