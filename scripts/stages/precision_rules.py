"""Frozen TileOPs dispatch metadata. No kernel imports in PR review or JSON generation."""
import json
import math
from pathlib import Path

PROTOCOL = "2026-12-30-tileops-v2"
ASCEND_REF = "2362d1e9d7f48407867bd2463b0bbfee3ab2c023"
REGISTRY = json.loads(Path(__file__).with_name("tileops_rules.json").read_bytes())


def json_params(params):
    # SSDChunkCumsum's unbounded upper clamp. JSON has no numeric infinity.
    return {**params, "dt_max": "Infinity"} if params.get("dt_max") == math.inf else params


def kind_for(op, params):
    if op == "MLAKVCacheWriteFwdOp":
        return "custom" if "positions" in params else "exact"
    return REGISTRY["operators"][op]["kind"]


def method_for(op, params):
    methods = REGISTRY["operators"][op]["methods"]
    if op == "GQADenseFwdOp":
        # benchmarks/_cases/attention.py: _gqa_dense_workload
        return methods[1] if "q_scale" in params or "rope_cos" in params else methods[0]
    return methods[0]
