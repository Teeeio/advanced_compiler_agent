#!/usr/bin/env bash
set +e
cd /workspace/.tmp-shared-expert-mbu
source env.sh
echo "### precision cand_k1 --level all"
$PY cand_k1.py --level all 2>&1 | tail -3
run() { tag=$1; mod=$2; w=$3; reps=$4; echo "### $tag $mod $w";
  $PY harness/capture.py --impl /workspace/.tmp-shared-expert-mbu/$mod.py --workload $w --tag $tag --repeats $reps 2>&1 | tail -3; }
for r in 1 2 3; do
  run k1_ab_base_r${r} cand_mbu kimi-k2-t1 2
  run k1_ab_cand_r${r} cand_k1 kimi-k2-t1 2
done
run k1_guard_t32 cand_k1 ds-v3-t32-bf16 2
run k1_guard_glm cand_k1 glm45-t32 2
run k1_guard_4096 cand_k1 ds-v3-t4096 1
