#!/usr/bin/env bash
set +e
cd /workspace/.tmp-shared-expert-mbu
source env.sh
echo "### precision cand_k3 --level all"
$PY cand_k3.py --level all 2>&1 | tail -4
run() { tag=$1; mod=$2; w=$3; reps=$4; cfg=$5; echo "### $tag $w cfg=$cfg";
  extra=""; [ -n "$cfg" ] && extra="--config $cfg";
  $PY harness/capture.py --impl /workspace/.tmp-shared-expert-mbu/$mod.py --workload $w --tag $tag --repeats $reps $extra 2>&1 | tail -4; }
run k3_glm_downs2 cand_k2 glm45-t32 2 '{"down_ns":2}'
run k3_t32_downs2 cand_k2 ds-v3-t32-bf16 2 '{"down_ns":2}'
run k3_t32_gubk448 cand_k2 ds-v3-t32-bf16 2 '{"gu_bk":448}'
run k3_t1_wload2 cand_wload2 kimi-k2-t1 2 '{}'
run k3_t32bf_wload2 cand_wload2 ds-v3-t32-bf16 2 '{}'
run k3_t32fp_wload2 cand_wload2 ds-v3-t32-fp16 2 '{}'
run k3_glm_wload2 cand_wload2 glm45-t32 2 '{}'
