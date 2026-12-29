#!/usr/bin/env bash
set +e
cd /workspace/.tmp-shared-expert-mbu
source env.sh
run() { tag=$1; reps=$2; cfg=$3; echo "### $tag cfg=$cfg";
  $PY harness/capture.py --impl /workspace/.tmp-shared-expert-mbu/cand_mbu.py --workload glm45-t32 --tag $tag --repeats $reps --config "$cfg" 2>&1 | tail -4; }
run g45_base 2 '{}'
run g45_bk384_ns2 2 '{"down_bk":384,"down_ns":2}'
run g45_bk512_ns2 2 '{"down_bk":512,"down_ns":2}'
run g45_bk384 2 '{"down_bk":384}'
run g45_bk512 2 '{"down_bk":512}'
