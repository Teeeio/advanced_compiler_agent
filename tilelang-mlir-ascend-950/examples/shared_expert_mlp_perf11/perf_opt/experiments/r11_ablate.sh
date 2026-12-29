#!/usr/bin/env bash
set +e
cd /workspace/.tmp-shared-expert-mbu
source env.sh
run() { tag=$1; mod=$2; w=$3; reps=$4; cfg=$5; echo "### $tag $mod $w cfg=$cfg";
  extra=""; [ -n "$cfg" ] && extra="--config $cfg";
  $PY harness/capture.py --impl /workspace/.tmp-shared-expert-mbu/$mod.py --workload $w --tag $tag --repeats $reps $extra 2>&1 | tail -4; }
# ablation tiers
run r11_abl_dma_t32 ablate_gu ds-v3-t32-bf16 2 '{"mode":"dma"}'
run r11_abl_gemmfix_t32 ablate_gu ds-v3-t32-bf16 2 '{"mode":"gemm_fix"}'
run r11_abl_full_t32 cand_k2 ds-v3-t32-bf16 2 ''
run r11_abl_dma_glm ablate_gu glm45-t32 2 '{"mode":"dma"}'
run r11_abl_gemmfix_glm ablate_gu glm45-t32 2 '{"mode":"gemm_fix"}'
run r11_abl_full_glm cand_k2 glm45-t32 2 ''
# stock small tests
run r11_t1_base cand_k2 kimi-k2-t1 2 ''
run r11_t1_silu cand_silu kimi-k2-t1 2 ''
run r11_t1_down384 cand_k2 kimi-k2-t1 2 '{"down_bk":384,"down_ns":2}'
