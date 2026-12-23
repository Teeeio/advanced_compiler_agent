"""Replay two actual 910B2C receipts against a temporary ledger. No SSH, NPU or GitHub."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pilot
from study import control, report

ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT / "reports/verification/910b2c-study/rms-experience"
SEARCH = ROOT / "tilelang-mlir-ascend-950/.agents/tools/kb_search.py"


class PublicationTest(unittest.TestCase):
    def test_publish_retrieve_transfer(self):
        state = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (state / "inbox").mkdir()
        recorded = json.loads((ARCHIVE / "lineage.json").read_bytes())
        head = "3b5a09853aa906d803de2f4bfcbede6daa2f18a9"
        pr = dict(number=35, state="open", draft=False, user=dict(id=1, login="offline"),
                  head=dict(sha=head, ref="feat/910-rms-experience", repo=dict(full_name=pilot.REPO)),
                  base=dict(ref="feat/910-agent-dba"))
        self.enterContext(patch.object(pilot, "github", return_value=[pr]))
        modules = ["rms_writeback", "rms_transfer"]
        pilot.write(state / "study-target-pr35.json", dict(pr=35, head=head, modules=modules,
                                                         hashes=control.hashes(modules)))
        snapshot = state / "verification.json"

        def sync(i):
            jobs = pilot.sync(state, {"authors": [1]})
            self.assertEqual({k: j["status"] for k, j in jobs.items()},
                             {j["run_id"]: j["statuses"][i] for j in recorded["jobs"]})
            return json.loads(snapshot.read_bytes())

        def receive(filename, digest):
            blob = (ARCHIVE / filename).read_bytes()
            self.assertEqual(hashlib.sha256(blob).hexdigest(), digest)
            (state / "inbox" / filename).write_bytes(blob)
            return json.loads(blob)

        self.assertEqual(sync(0)["facts"], [])
        a = receive("source.json", "c95fe84a4b337b28dbc82b7a2ed7bdf6e67273faa2e1c47e3dcddb3132c15220")
        released = sync(1)
        self.assertEqual(len({tuple(f["evidence"]) for f in released["facts"] if f["kind"] == "strategy"}), 2)
        ready = sync(2)
        self.assertEqual(ready["facts"], released["facts"])
        for job in ready["jobs"]:
            if job["module"] != "rms_transfer":
                continue
            source = job["case"].replace("405b", "8b")
            for device in ("Ascend910B2C", "Ascend950PR"):
                result = subprocess.check_output([sys.executable, "-B", "-X", "utf8", str(SEARCH),
                    "--verified-file", str(snapshot), "--device", device, "--operator", job["op"], "--case", source])
                hits = json.loads(result)["results"]
                if device == control.DEVICE:
                    self.assertEqual([x["id"] for x in hits if x["kind"] == "strategy"], [job["guided_by"]])
                else:
                    self.assertEqual(hits, [])
        b = receive("transfer.json", "93cb6a54b238857bf4d4f92f6a409fa7a952fb05da9674da4b98b49aff970159")
        final = sync(3)
        self.assertEqual(a["environment"], b["environment"])
        self.assertEqual(a["device"], b["device"])
        self.assertEqual(final["facts"], recorded["facts"])
        self.assertEqual({j["id"]: j.get("guided_by") for j in final["jobs"]},
                         {j["run_id"]: j["guided_by"] for j in recorded["jobs"]})
        report.generate(dict(a, results=a["results"] + b["results"]), final, state)
        for name in ("summary.md", "cases.csv"):
            self.assertEqual((state / name).read_text("utf8"), (ARCHIVE / name).read_text("utf8"))
