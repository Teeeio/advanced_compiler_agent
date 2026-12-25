# AmaxFwdOp 复现说明

本目录的 `amax.py` 是 R56 测量的 R55 实现，对应 R56 的 `ref`。文件 SHA-256 为 `e985b68900383541a445d5d8c9db28b34a3b7235a902ed24ce3e7d53990bf98a`，与上一级 `environment.json` 的 `artifact_sha256` 一致。

对照上一级环境指纹，在获准使用且空闲的单张 950PR 上运行。准备两个独立的、使用 LF 换行的检出目录。将 `UPSTREAM` 指向 [TileOPs 基线](https://github.com/xiaolv-667/advanced_compiler_agent/tree/479b66f5396335d074ea5dbf6fc25aab64c862ca) 的仓库根目录，将 `TOOLS` 指向[计时器及其依赖](https://github.com/Teeeio/advanced_compiler_agent/tree/2f22dc2bcdf24210220b10c4dc6fd3e736ba15cc)的仓库根目录。两个变量均用绝对路径。由本目录执行下列命令。

```bash
set -euo pipefail
run="$(mktemp -d)"
cp -R "$UPSTREAM/TileOPs-ascend950" "$run/base"
cp amax.py "$run/base/src/tileops/kernels/ascend/reduction/amax.py"
export PYTHONPATH="$TOOLS/tilelang-mlir-ascend-950/.agents/tools:${PYTHONPATH:-}"
export ASCEND_NPU_ARCH=dav-3510 TILELANG_CACHE_DIR="$run/cache"
cd "$run"
mkdir ref
python "$TOOLS/scripts/verification/amax950/bench.py" ref 15 long-seq-bfloat16,3d-multidim-float16,hidden-state-float16,hidden-state-bfloat16,mlp-intermediate-float32
```

核对新生成的 `ref/environment.json` 中的算子、运行树和脚本指纹。每例预热 3 次、采样 15 次，按设备忙碌时间并集的均值换算 MBU。上一级 `results.jsonl` 是 R56 原版整轮 5 例开发记录。
