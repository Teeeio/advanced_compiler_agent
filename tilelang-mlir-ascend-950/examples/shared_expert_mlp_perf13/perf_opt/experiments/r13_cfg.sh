#!/usr/bin/env bash
set +e
cd /workspace/.tmp-shared-expert-mbu
source env.sh
run() { tag=$1; w=$2; reps=$3; cfg=$4; echo "### $tag $w cfg=$cfg";
  $PY harness/capture.py --impl /workspace/.tmp-shared-expert-mbu/cand_silu.py --workload $w --tag $tag --repeats $reps --config "$cfg" 2>&1 | tail -3; }
# baselines same session
run r13_glm_base glm45-t32 2 '{}'
run r13_t32_base ds-v3-t32-bf16 2 '{}'
run r13_t1_base kimi-k2-t1 2 '{}'
# glm45 down configs
run r13_glm_d192ns3 glm45-t32 2 '{"down_bk":192,"down_ns":3}'
run r13_glm_d192ns4 glm45-t32 2 '{"down_bk":192,"down_ns":4}'
run r13_glm_d256ns4 glm45-t32 2 '{"down_bk":256,"down_ns":4}'
# t32 configs
run r13_t32_gu256ns4 ds-v3-t32-bf16 2 '{"gu_bk":256,"gu_ns":4}'
run r13_t32_d256ns3 ds-v3-t32-bf16 2 '{"down_bk":256,"down_ns":3}'
run r13_t32_d128ns4 ds-v3-t32-bf16 2 '{"down_bk":128,"down_ns":4}'
run r13_t32_d128ns5 ds-v3-t32-bf16 2 '{"down_bk":128,"down_ns":5}'
run r13_t32_d128ns6 ds-v3-t32-bf16 2 '{"down_bk":128,"down_ns":6}'
# kimi-t1 configs
run r13_t1_d256ns3 kimi-k2-t1 2 '{"down_bk":256,"down_ns":3}'
run r13_t1_d128ns4 kimi-k2-t1 2 '{"down_bk":128,"down_ns":4}'
run r13_t1_d128ns5 kimi-k2-t1 2 '{"down_bk":128,"down_ns":5}'
run r13_t1_d128ns6 kimi-k2-t1 2 '{"down_bk":128,"down_ns":6}'
run r13_t1_gu256ns2 kimi-k2-t1 2 '{"gu_bk":256,"gu_ns":2}'
