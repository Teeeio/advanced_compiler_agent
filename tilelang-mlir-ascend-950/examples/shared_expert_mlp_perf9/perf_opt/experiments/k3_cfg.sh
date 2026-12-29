#!/usr/bin/env bash
set +e
cd /workspace/.tmp-shared-expert-mbu
source env.sh
run() { tag=$1; w=$2; reps=$3; cfg=$4; echo "### $tag $w cfg=$cfg";
  $PY harness/capture.py --impl /workspace/.tmp-shared-expert-mbu/cand_k2.py --workload $w --tag $tag --repeats $reps --config "$cfg" 2>&1 | tail -4; }
run k3_t1_base kimi-k2-t1 2 '{}'
run k3_t1_downs2 kimi-k2-t1 2 '{"down_ns":2}'
run k3_t1_dbk256ns2 kimi-k2-t1 2 '{"down_bk":256,"down_ns":2}'
run k3_t1_dbn128_bk512ns2 kimi-k2-t1 2 '{"down_bn":128,"down_bk":512,"down_ns":2}'
run k3_t1_dbn128_bk256ns2 kimi-k2-t1 2 '{"down_bn":128,"down_bk":256,"down_ns":2}'
run k3_t1_dbn128_bk512 kimi-k2-t1 2 '{"down_bn":128,"down_bk":512}'
run k3_t1_dbn128 kimi-k2-t1 2 '{"down_bn":128}'
run k3_t32_base ds-v3-t32-bf16 2 '{}'
run k3_t32_dbn128_bk512ns2 ds-v3-t32-bf16 2 '{"down_bn":128,"down_bk":512,"down_ns":2}'
run k3_t32_dbn128_bk256ns3 ds-v3-t32-bf16 2 '{"down_bn":128,"down_bk":256,"down_ns":3}'
run k3_t32_dbn128_bk512ns3 ds-v3-t32-bf16 2 '{"down_bn":128,"down_bk":512,"down_ns":3}'
