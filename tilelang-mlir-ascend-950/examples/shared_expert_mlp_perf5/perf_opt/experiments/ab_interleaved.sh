#!/usr/bin/env bash
set +e
cd /workspace/.tmp-shared-expert-mbu
source env.sh
for w in kimi-k2-t512 ds-v3-t4096 ds-v3-t32-bf16 ds-v3-t32-fp16 glm45-t32 kimi-k2-t1; do
  for round in 1 2 3; do
    for arm in base cand_store_down; do
      imp=/workspace/.tmp-shared-expert-mbu/baseline.py
      [ "$arm" = "cand_store_down" ] && imp=/workspace/.tmp-shared-expert-mbu/cand_store_down.py
      tag="ab_${arm}_r${round}"
      echo "### $w $round $arm"
      $PY harness/capture.py --impl $imp --workload $w --tag $tag --repeats 2 2>&1 | tail -3
    done
  done
done
