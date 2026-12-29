#!/usr/bin/env bash
set +e
cd /workspace/.tmp-shared-expert-mbu
source env.sh
echo "### precision cand_mega --level all"
$PY cand_mega.py --level all 2>&1 | tail -5
run() { tag=$1; mod=$2; w=$3; reps=$4; cfg=$5; echo "### $tag $mod $cfg";
  extra=""; [ -n "$cfg" ] && extra="--config $cfg";
  $PY harness/capture.py --impl /workspace/.tmp-shared-expert-mbu/$mod.py --workload $w --tag $tag --repeats $reps $extra 2>&1 | tail -4; }
for r in 1 2; do
  run mega_glm_base_r${r} cand_k2 glm45-t32 2 ''
  run mega_glm_cand_r${r} cand_mega glm45-t32 2 ''
done
run mega_glm_dns2 cand_mega glm45-t32 2 '{"down_ns":2}'
