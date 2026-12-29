#!/usr/bin/env bash
set +e
cd /workspace/.tmp-shared-expert-mbu
source env.sh
run() { tag=$1; mod=$2; w=$3; reps=$4; echo "### $tag $mod $w";
  $PY harness/capture.py --impl /workspace/.tmp-shared-expert-mbu/$mod.py --workload $w --tag $tag --repeats $reps 2>&1 | tail -4; }
run r13c_base_glm cand_silu glm45-t32 2
run r13c_nohint_glm cand_nohint glm45-t32 2
run r13c_unroll_glm cand_unroll glm45-t32 2
run r13c_static_glm cand_static glm45-t32 2
run r13c_base_t32 cand_silu ds-v3-t32-bf16 2
run r13c_nohint_t32 cand_nohint ds-v3-t32-bf16 2
run r13c_static_t32 cand_static ds-v3-t32-bf16 2
run r13c_base_t1 cand_silu kimi-k2-t1 2
run r13c_silupipe_t1 cand_silupipe kimi-k2-t1 2
