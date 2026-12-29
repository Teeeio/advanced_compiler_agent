#!/usr/bin/env bash
set +e
cd /workspace/.tmp-shared-expert-mbu
source env.sh
echo "### precision cand_k2 --level all"
$PY cand_k2.py --level all 2>&1 | tail -6
run() { tag=$1; mod=$2; w=$3; reps=$4; echo "### $tag $mod $w";
  $PY harness/capture.py --impl /workspace/.tmp-shared-expert-mbu/$mod.py --workload $w --tag $tag --repeats $reps 2>&1 | tail -3; }
for r in 1 2 3; do
  run k2_ab_base_r${r} cand_k1 ds-v3-t32-bf16 2
  run k2_ab_cand_r${r} cand_k2 ds-v3-t32-bf16 2
  run k2_ab_base_fp_r${r} cand_k1 ds-v3-t32-fp16 2
  run k2_ab_cand_fp_r${r} cand_k2 ds-v3-t32-fp16 2
done
run k2_guard_glm cand_k2 glm45-t32 2
run k2_guard_t1 cand_k2 kimi-k2-t1 2
run k2_guard_4096 cand_k2 ds-v3-t4096 1
