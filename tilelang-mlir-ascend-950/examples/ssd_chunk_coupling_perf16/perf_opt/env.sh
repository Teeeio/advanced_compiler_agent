#!/usr/bin/env bash
# Stage 4 perf16 measurement environment (task examples/ssd_chunk_coupling_perf16).
# Usage:  source perf_opt/env.sh
source /workspace/lvpanhao/advanced_compiler_agent/tilelang-mlir-ascend-950/.agents/platforms/toolchains/ascend/env-950pr.sh
export TMPDIR=/workspace
export TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-ssd16
export TILEOPS_TASK_DIR=/workspace/lvpanhao/advanced_compiler_agent/tilelang-mlir-ascend-950/examples/ssd_chunk_coupling_perf16
export PYTHONPATH=/workspace/lvpanhao/advanced_compiler_agent/tilelang-mlir-ascend-950/examples/TileOPs:${PYTHONPATH:-}
cd /workspace/lvpanhao/advanced_compiler_agent/tilelang-mlir-ascend-950/examples/ssd_chunk_coupling_perf16/perf_opt
