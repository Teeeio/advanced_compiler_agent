#!/usr/bin/env bash
set +e
cd /workspace/.tmp-shared-expert-mbu
source env.sh
echo "### precision cand_mbu --level all"
$PY cand_mbu.py --level all 2>&1 | tail -4
run() { tag=$1; mod=$2; w=$3; reps=$4; echo "### $tag $mod $w";
  $PY harness/capture.py --impl /workspace/.tmp-shared-expert-mbu/$mod.py --workload $w --tag $tag --repeats $reps 2>&1 | tail -3; }
for r in 1 2 3; do
  run mbu2_base_r${r} base_r5 glm45-t32 2
  run mbu2_cand_r${r} cand_mbu glm45-t32 2
done
run mbu2_base_t32bf base_r5 ds-v3-t32-bf16 2
run mbu2_cand_t32bf cand_mbu ds-v3-t32-bf16 2
run mbu2_base_t32fp base_r5 ds-v3-t32-fp16 2
run mbu2_cand_t32fp cand_mbu ds-v3-t32-fp16 2
run mbu2_base_t1 base_r5 kimi-k2-t1 2
run mbu2_cand_t1 cand_mbu kimi-k2-t1 2
run mbu2_base_4096 base_r5 ds-v3-t4096 1
run mbu2_cand_4096 cand_mbu ds-v3-t4096 1
