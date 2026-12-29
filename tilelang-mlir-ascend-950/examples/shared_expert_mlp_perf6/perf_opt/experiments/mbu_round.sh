#!/usr/bin/env bash
set +e
cd /workspace/.tmp-shared-expert-mbu
source env.sh
run() { tag=$1; mod=$2; w=$3; reps=$4; cfg=$5; echo "### $tag $w cfg=$cfg";
  extra=""; [ -n "$cfg" ] && extra="--config $cfg";
  $PY harness/capture.py --impl /workspace/.tmp-shared-expert-mbu/$mod.py --workload $w --tag $tag --repeats $reps $extra 2>&1 | tail -4; }
for w in ds-v3-t32-bf16 ds-v3-t32-fp16 glm45-t32 kimi-k2-t1; do
  for r in 1 2 3; do
    run mbu_base_r5_r${r} base_r5 $w 2 ""
    run mbu_wload_dec_r${r} cand_wload_dec $w 2 ""
  done
done
run mbu_guard_base_r1 base_r5 ds-v3-t4096 1 ""
run mbu_guard_cand_r1 cand_wload_dec ds-v3-t4096 1 ""
run mbu_guard_base_r2 base_r5 kimi-k2-t512 1 ""
run mbu_guard_cand_r2 cand_wload_dec kimi-k2-t512 1 ""
# decode / tiny config overrides on round5 base
run cfg_mbu_glm_bn192 base_r5 glm45-t32 2 '{"down_bn":192}'
run cfg_mbu_glm_bk256 base_r5 glm45-t32 2 '{"down_bk":256}'
run cfg_mbu_glm_bn192_bk256 base_r5 glm45-t32 2 '{"down_bn":192,"down_bk":256}'
run cfg_mbu_glm_bk256_ns2 base_r5 glm45-t32 2 '{"down_bk":256,"down_ns":2}'
run cfg_mbu_t32_bk256 base_r5 ds-v3-t32-bf16 2 '{"down_bk":256}'
run cfg_mbu_t32_ns2 base_r5 ds-v3-t32-bf16 2 '{"down_ns":2}'
run cfg_mbu_t1_bk256 base_r5 kimi-k2-t1 2 '{"block_k":256}'
run cfg_mbu_t1_gu_bk256 base_r5 kimi-k2-t1 2 '{"gu_bk":256,"down_bk":256}'
