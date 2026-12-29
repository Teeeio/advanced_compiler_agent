#!/usr/bin/env bash
set +e
cd /workspace/.tmp-shared-expert-mbu
source env.sh
run() { tag=$1; w=$2; reps=$3; cfg=$4; echo "### $tag $w cfg=$cfg";
  $PY harness/capture.py --impl /workspace/.tmp-shared-expert-mbu/cand_k2.py --workload $w --tag $tag --repeats $reps --config "$cfg" 2>&1 | tail -4; }
run k2_base_bf16 ds-v3-t32-bf16 2 '{}'
run k2_bn96_bf16 ds-v3-t32-bf16 2 '{"gu_bn":192}'
run k2_bn80_bk256_bf16 ds-v3-t32-bf16 2 '{"gu_bk":256}'
run k2_bn80_bk256_ns3_bf16 ds-v3-t32-bf16 2 '{"gu_bk":256,"gu_ns":3}'
run k2_bn80_bk128_bf16 ds-v3-t32-bf16 2 '{"gu_bk":128,"gu_ns":3}'
run k2_bn112_bf16 ds-v3-t32-bf16 2 '{"gu_bn":224}'
run k2_bn80_fp16 ds-v3-t32-fp16 2 '{}'
run k2_bn96_fp16 ds-v3-t32-fp16 2 '{"gu_bn":192}'
