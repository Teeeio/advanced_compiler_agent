"""Replays do not run a device or replace the Stage 4 kernel checks."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operator_trial import RELATIVE, main, measured_artifact, prepare, review
from test_statectl import _stage4_workload_artifacts, make_repo, op_dir, sc

SPEC = dict(
    model="test-model",
    budget=1,
    max_slowdown_pct=5,
    operators={
        "t": dict(metric="mbu", cases=["quick", "slow"]),
        "peer": dict(metric="mfu", cases=["shared"]),
    },
    ideas=[
        dict(
            id="direct",
            cost=2,
            cases=[dict(op="t", case_id="quick", saved_us=1, path="direct")],
        )
    ],
)


def write_run(folder, times=(10, 100, 40), **values):
    folder.mkdir(parents=True, exist_ok=True)
    keys = [
        (op, cid)
        for op, op_spec in SPEC["operators"].items()
        for cid in op_spec["cases"]
    ]
    env = dict(
        device="Ascend950PR_9579",
        protocol="fixture",
        metric="mean_device_busy_union_ms",
        repeats=2,
        mbu_peak=1e8,
        mfu_peak=2e8,
        source_sha256="1" * 64,
        script_sha256="a" * 64,
        selected=keys,
    )
    env.update(values)
    (folder / "environment.json").write_text(json.dumps(env))
    rows = []
    for (op, cid), us in zip(keys, times):
        rows.append(
            dict(
                op=op,
                case_id=cid,
                status="measured",
                seed=42,
                params=[3, 4],
                flops=1000,
                declared_bytes=800,
                backend="direct",
                latency_ms=us / 1000,
                samples_ms=[us / 1000] * 2,
                records=[dict(latency_ms=us / 1000)] * 2,
                correctness=dict(
                    checked_outputs=1, total_outputs=1, unchecked_reason=None
                ),
                mbu_pct=800 / us,
                mfu_pct=500 / us,
            )
        )
    (folder / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def test_whole_operator_and_shared_regressions(tmp_path):
    write_run(tmp_path)
    trial = prepare(SPEC, tmp_path, [])
    # Huge speedup of short case lifts mean MBU but hides an overall latency loss.
    write_run(tmp_path, (8, 104, 41), source_sha256="2" * 64)
    result = review(trial, tmp_path)
    assert result["decision"] == "hold"
    assert result["operators"]["t"]["gain_pp"] > 0
    assert "t: mean device time increased" in result["reasons"]
    assert "peer: mean utilization declined" in result["reasons"]
    # Conversely, mean time and score can improve despite a single large loss.
    write_run(tmp_path, (3, 106, 40), source_sha256="2" * 64)
    assert review(trial, tmp_path)["reasons"] == ["t/slow: case slowdown 6.000%"]


@pytest.mark.parametrize(
    "change",
    [
        "duplicate",
        "missing",
        "failed",
        "inputs",
        "unchecked",
        "score",
        "sample",
        "environment",
        "selection",
    ],
)
def test_reject_incomparable_receipts(tmp_path, change):
    rows = write_run(tmp_path)
    trial = prepare(SPEC, tmp_path, [])
    if change == "duplicate":
        rows.append(rows[0])
    elif change == "missing":
        rows.pop()
    elif change == "failed":
        rows[0]["status"] = "failed"
    elif change == "unchecked":
        rows[0]["correctness"]["checked_outputs"] = 0
    elif change == "score":
        rows[0]["mbu_pct"] = 99
    elif change == "inputs":
        rows[0]["seed"] = 19
    elif change == "sample":
        rows[0]["samples_ms"].pop()
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if change == "environment":
        write_run(tmp_path, device="different")
    if change == "selection":
        write_run(tmp_path, selected=[["t", "quick"]])
    with pytest.raises(ValueError):
        review(trial, tmp_path)


def test_runner_reads_loaded_callable(tmp_path):
    path = tmp_path / "plan.json"
    path.write_bytes(b"plan")
    meta = measured_artifact(write_run, path, ["direct"])
    assert (
        meta["artifact_sha256"]
        == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    )
    assert meta["plan_sha256"] == hashlib.sha256(b"plan").hexdigest()
    assert meta["selected_ideas"] == ["direct"]


def test_matrix_and_replay(tmp_path, monkeypatch, capsys):
    write_run(tmp_path / "baseline")
    output = tmp_path / "matrix"
    spec = tmp_path / "spec.json"
    blocked = dict(
        id="big",
        cost=1,
        cases=[
            dict(
                op="t",
                case_id="slow",
                saved_us=1,
                signals=dict(resident_bytes=201, capacity_bytes=200),
            )
        ],
    )
    spec.write_text(json.dumps(dict(SPEC, ideas=[blocked, *SPEC["ideas"]])))
    monkeypatch.setattr(
        sys,
        "argv",
        ["trial", "matrix", str(spec), str(tmp_path / "baseline"), str(output)],
    )
    assert main() == 0
    arms = json.loads(capsys.readouterr().out)
    assert len({v["plan_sha256"] for v in arms.values()}) == 8
    assert arms["control"]["scheduled"] == ["big"]
    assert arms["priority"]["scheduled"] == arms["npu"]["scheduled"] == ["direct"]
    assert arms["routes"]["scheduled"] == ["big"]
    with pytest.raises(FileExistsError):
        main()
    write_run(tmp_path / "candidate", (7, 103, 41), source_sha256="2" * 64)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "trial",
            "replay",
            str(output / "control" / RELATIVE / "plan.json"),
            str(tmp_path / "candidate"),
        ],
    )
    assert main() == 1
    assert json.loads(capsys.readouterr().out)["decision"] == "hold"


def test_trial_blocks_complete_and_preserves_existing_gate(tmp_path):
    d = op_dir(make_repo(tmp_path))
    _stage4_workload_artifacts(d)
    original = d / "t.py"
    original.write_bytes(b"# baseline\n")
    folder = d / RELATIVE
    init = [
        "init",
        "--dir",
        str(d),
        "--op",
        "t",
        "--scenario",
        "optimize",
        "--project",
        "proj",
        "--operator-trial",
        str(tmp_path / "base"),
    ]
    assert sc(*init)[0] == 1
    write_run(
        tmp_path / "base",
        artifact_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
    )
    trial = prepare(SPEC, tmp_path / "base", ["priority", "routes"])
    folder.mkdir(parents=True)
    path = folder / "plan.json"
    raw = json.dumps(trial).encode()
    trial["baseline"]["rows"].pop()
    path.write_text(json.dumps(trial))
    assert sc(*init)[0] == 1
    path.write_bytes(raw)
    assert sc(*init)[0] == 0
    rc, start = sc("start", "4", "--dir", str(d))
    assert rc == 0 and start["operator_trial"]["scheduled"] == ["direct"]
    # Reach the existing retry limit in a separate copy of the in-progress state.
    other = op_dir(make_repo(tmp_path, "retry"))
    state = json.loads((d / ".stage_state.json").read_bytes())
    state["stage_retry_count"]["4"] = 9
    (other / ".stage_state.json").write_text(json.dumps(state))
    rc, aborted = sc("fail", "4", "--dir", str(other), "--reason", "regression")
    assert rc == 0 and aborted["phase"] == "FAILED"
    assert (
        json.loads((other / ".stage_state.json").read_bytes())["final_artifact"] is None
    )
    commit = ["complete", "4", "--dir", str(d)]
    rc, out = sc(*commit)
    assert rc == 1 and "S4-OPERATOR-TRIAL" in {f["rule_id"] for f in out["failures"]}
    proof = dict(
        source_sha256="2" * 64,
        artifact_sha256=hashlib.sha256((d / "perf_opt/t.py").read_bytes()).hexdigest(),
        plan_sha256=start["operator_trial"]["sha256"],
        selected_ideas=["direct"],
    )
    write_run(folder / "candidate", (8, 100, 41), **proof)
    rc, out = sc(*commit)
    assert rc == 1 and "peer" in str(out["failures"])
    write_run(
        folder / "candidate", (8, 100, 40), **dict(proof, artifact_sha256="d" * 64)
    )
    assert sc(*commit)[0] == 1
    rows = write_run(folder / "candidate", (8, 100, 40), **proof)
    rows[0]["backend"] = "staged"
    (folder / "candidate/results.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    assert sc(*commit)[0] == 1
    write_run(folder / "candidate", (8, 100, 40), **proof)
    path.write_bytes(raw + b" ")
    assert sc(*commit)[0] == 1
    path.write_bytes(raw)
    rc, out = sc(*commit)
    assert rc == 0, out
    state = json.loads((d / ".stage_state.json").read_bytes())
    assert state["phase"] == "DONE"
    assert sc("set", "--dir", str(d), "--final-artifact", "unverified.py")[0] == 1
    assert any(
        p.endswith("operator/candidate/results.jsonl") for p in state["artifact_hashes"]
    )
    assert sc("verify", "--dir", str(d))[0] == 0
    (d / "perf_opt/t.py").write_bytes(b"# changed after approval\n")
    assert sc("snapshot", "--dir", str(d))[0] == 0
    assert sc("verify", "--dir", str(d))[0] == 1
