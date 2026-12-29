#!/usr/bin/env bash
set +e
cd /workspace/.tmp-shared-expert-mbu
source env.sh
run() { tag=$1; mod=$2; w=$3; echo "### $tag $mod $w";
  $PY harness/capture.py --impl /workspace/.tmp-shared-expert-mbu/$mod.py --workload $w --tag $tag --repeats 2 2>&1 | tail -3; }
for r in 1 2 3; do
  run k9ab_base_r${r} cand_k2 glm45-t32
  run k9ab_wl_r${r} cand_wload2 glm45-t32
  run k9ab_base_bf_r${r} cand_k2 ds-v3-t32-bf16
  run k9ab_wl_bf_r${r} cand_wload2 ds-v3-t32-bf16
  run k9ab_base_fp_r${r} cand_k2 ds-v3-t32-fp16
  run k9ab_wl_fp_r${r} cand_wload2 ds-v3-t32-fp16
done
