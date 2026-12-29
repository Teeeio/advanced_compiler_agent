#!/usr/bin/env bash
set +e
cd /workspace/.tmp-shared-expert-mbu
source env.sh
run() { tag=$1; reps=$2; cfg=$3; echo "### $tag cfg=$cfg";
  extra=""; [ -n "$cfg" ] && extra="--config $cfg";
  $PY harness/capture.py --impl /workspace/.tmp-shared-expert-mbu/cand_silu.py --workload glm45-t32 --tag $tag --repeats $reps $extra 2>&1 | tail -3; }
for r in 1 2 3; do
  run r12_d4_ab_base_r${r} 2 ''
  run r12_d4_ab_cand_r${r} 2 '{"down_ns":4}'
done
