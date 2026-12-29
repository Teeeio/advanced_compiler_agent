#!/usr/bin/env bash
set +e
cd /workspace/.tmp-shared-expert-mbu
source env.sh
run() { tag=$1; w=$2; reps=$3; cfg=$4; echo "### $tag $w cfg=$cfg";
  extra=""; [ -n "$cfg" ] && extra="--config $cfg";
  $PY harness/capture.py --impl /workspace/.tmp-shared-expert-mbu/base_r5.py --workload $w --tag $tag --repeats $reps $extra 2>&1 | tail -3; }
for r in 1 2 3; do
  run abmbu_base_r${r} glm45-t32 2 ""
  run abmbu_bn192_r${r} glm45-t32 2 '{"down_bn":192}'
done
for r in 1 2 3; do
  run abmbu_base_r${r} ds-v3-t32-bf16 2 ""
  run abmbu_ns2_r${r} ds-v3-t32-bf16 2 '{"down_ns":2}'
  run abmbu_base_r${r} ds-v3-t32-fp16 2 ""
  run abmbu_ns2_r${r} ds-v3-t32-fp16 2 '{"down_ns":2}'
done
