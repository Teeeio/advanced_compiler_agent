#!/usr/bin/env bash
set +e
cd /workspace/.tmp-shared-expert-mbu
source env.sh
run() { tag=$1; mod=$2; w=$3; reps=$4; echo "### $tag $mod $w";
  $PY harness/capture.py --impl /workspace/.tmp-shared-expert-mbu/$mod.py --workload $w --tag $tag --repeats $reps 2>&1 | tail -3; }
for r in 1 2 3; do
  run r13ab_base_r${r} cand_silu glm45-t32 2
  run r13ab_staticd_r${r} cand_static_down glm45-t32 2
  run r13ab_unroll_r${r} cand_unroll glm45-t32 2
  run r13ab_nohint_r${r} cand_nohint glm45-t32 2
done
