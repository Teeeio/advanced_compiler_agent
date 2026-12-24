"""Whole-operator priority and independent route / NPU ablations."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operator_plan import plan


ROWS = [
    dict(op="a", case_id="short", us=50, score=80, path="staged"),
    dict(op="a", case_id="long", us=10_000, score=90, path="unknown"),
    dict(op="b", case_id="long", us=100, score=75, path="fused"),
]
SHORT = dict(op="a", case_id="short", saved_us=10)
LONG = dict(op="a", case_id="long", saved_us=100)


def test_priority_uses_complete_operator_means_signed_costs_and_stable_ties():
    ideas = [
        dict(id="large", cost=1, cases=[LONG]),
        dict(id="small", cost=2, cases=[SHORT]),
        dict(id="costly", cost=40, cases=[SHORT]),
        dict(id="tie", cost=2, cases=[SHORT]),
        dict(
            id="shared",
            cost=1,
            cases=[SHORT, dict(op="b", case_id="long", saved_us=-25)],
        ),
    ]
    assert plan(ROWS, ideas, set()) == [{"id": i["id"]} for i in ideas]
    ranked = plan(ROWS, ideas, {"priority"})
    assert [r["id"] for r in ranked] == ["small", "tie", "large", "costly", "shared"]
    assert ranked[0] == dict(id="small", gain_pp={"a": 10}, pp_per_second=5)
    assert ranked[-1]["gain_pp"] == {"a": 10, "b": -15}
    assert ranked[-1]["pp_per_second"] == -5


def test_routes_and_npu_can_be_removed_independently():
    signals = dict(
        single_token=True,
        tasks=36,
        cores=28,
        independent_tiles=True,
        resident_bytes=4096,
        capacity_bytes=4096,
    )
    cases = [
        dict(SHORT, path="direct", signals=signals),
        dict(LONG, signals={"skewed": True}),
    ]
    ideas = [dict(id="candidate", cost=1, cases=cases)]
    routes = plan(ROWS, ideas, {"routes"})[0]["checks"]
    npu = plan(ROWS, ideas, {"npu"})[0]["checks"]
    assert [r["kind"] for r in routes] == ["route_ab", "direct", "trace", "skew"]
    assert "staged" in routes[0]["action"] and "direct" in routes[0]["action"]
    assert [r["kind"] for r in npu] == ["tail", "reuse", "overlap"]
    assert "8/28" in npu[0]["action"]
    full = plan(ROWS, ideas, {"priority", "routes", "npu"})[0]
    assert full["checks"] == routes[:2] + npu + routes[2:]
    assert full["gain_pp"] == plan(ROWS, ideas, {"priority"})[0]["gain_pp"]


def test_no_false_tail_or_reuse_when_over_capacity():
    signals = dict(tasks=56, cores=28, resident_bytes=4097, capacity_bytes=4096)
    ideas = [dict(id="candidate", cost=1, cases=[dict(SHORT, signals=signals)])]
    result = plan(ROWS, ideas, {"routes", "npu"})[0]
    assert [c["kind"] for c in result["checks"]] == ["over_capacity"]


@pytest.mark.parametrize(
    "change",
    [
        dict(id=" "),
        dict(cost=0),
        dict(cost=True),
        dict(cost=float("nan")),
        dict(cases=[]),
        dict(cases=[SHORT, SHORT]),
        dict(cases=[dict(SHORT, op="other")]),
        dict(cases=[dict(SHORT, saved_us=50)]),
        dict(cases=[dict(SHORT, saved_us=float("-inf"))]),
        dict(cases=[dict(SHORT, signals={"tasks": 10})]),
        dict(cases=[dict(SHORT, signals={"skewed": "false"})]),
        dict(cases=[dict(SHORT, signals={"tasks": 10, "cores": 0})]),
    ],
)
def test_reject_invalid_ideas(change):
    idea = dict(id="first", cost=1, cases=[SHORT])
    with pytest.raises(ValueError):
        plan(ROWS, [{**idea, **change}], {"priority", "routes", "npu"})


def test_reject_duplicate_id_or_unknown_ablations():
    idea = dict(id="first", cost=1, cases=[SHORT])
    with pytest.raises(ValueError, match="unique"):
        plan(ROWS, [idea, idea], set())
    with pytest.raises(ValueError, match="feature"):
        plan(ROWS, [idea], {"typo"})
