#!/usr/bin/env bash
set +e
cd /workspace/.tmp-shared-expert-mbu
source env.sh
run() { tag=$1; w=$2; reps=$3; cfg=$4; echo "### $tag $w cfg=$cfg";
  $PY harness/capture.py --impl /workspace/.tmp-shared-expert-mbu/cand_silu.py --workload $w --tag $tag --repeats $reps --config "$cfg" 2>&1 | tail -4; }
run r12_glm_bk320ns3 glm45-t32 2 '{"gu_bk":320,"gu_ns":3}'
run r12_glm_dns4 glm45-t32 2 '{"down_ns":4}'
run r12_t32_dns4 ds-v3-t32-bf16 2 '{"down_ns":4}'
run r12_glm_base glm45-t32 2 '{}'
run r12_t32_base ds-v3-t32-bf16 2 '{}'
