#!/usr/bin/env bash
set +e
cd /workspace/.tmp-shared-expert-mbu
source env.sh
run() { tag=$1; mod=$2; w=$3; reps=$4; cfg=$5; echo "### $tag $w cfg=$cfg";
  extra=""; [ -n "$cfg" ] && extra="--config $cfg";
  $PY harness/capture.py --impl /workspace/.tmp-shared-expert-mbu/$mod.py --workload $w --tag $tag --repeats $reps $extra 2>&1 | tail -5; }
# Round A: store hint split (3 reps)
for c in cand_store cand_store_down cand_store_gu; do
  for w in ds-v3-t4096 kimi-k2-t512 ds-v3-t32-bf16 glm45-t32; do
    run ${c}_t3 $c $w 3 ""
  done
done
# Round B: decode config overrides on baseline
for cfg in '{"down_bk":256}' '{"down_bn":192}' '{"down_bn":192,"down_bk":256}' '{"down_bk":256,"down_ns":2}'; do
  run cfg_dec baseline ds-v3-t32-bf16 2 "$cfg"
  run cfg_dec baseline glm45-t32 2 "$cfg"
done
for cfg in '{"down_bk":256,"down_ns":2}' '{"gu_bk":256,"gu_ns":2}'; do
  run cfg_pre baseline kimi-k2-t512 2 "$cfg"
  run cfg_pre baseline ds-v3-t4096 2 "$cfg"
done
