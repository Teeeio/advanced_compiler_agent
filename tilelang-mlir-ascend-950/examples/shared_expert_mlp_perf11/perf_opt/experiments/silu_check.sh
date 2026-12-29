#!/usr/bin/env bash
set +e
cd /workspace/.tmp-shared-expert-mbu
source env.sh
echo "### precision cand_silu --level all"
$PY cand_silu.py --level all 2>&1 | tail -5
run() { tag=$1; mod=$2; w=$3; reps=$4; echo "### $tag $mod";
  $PY harness/capture.py --impl /workspace/.tmp-shared-expert-mbu/$mod.py --workload $w --tag $tag --repeats $reps 2>&1 | tail -4; }
for r in 1 2 3; do
  run r11_silu_ab_base_r${r} cand_k2 kimi-k2-t1 2
  run r11_silu_ab_cand_r${r} cand_silu kimi-k2-t1 2
done
