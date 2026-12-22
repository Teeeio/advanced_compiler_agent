"""Small synthetic captures, never entered in the study log."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from study import experiment, fla_oracle


class Replay(unittest.TestCase):
    def test_reject_moved_seed_or_modified_capture_before_loading(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        report = root / "diagnostics.csv"
        folder = report.with_suffix(".tensors")
        folder.mkdir()
        path = folder / "Op-case-75.pt"
        values = (torch.arange(4), None, torch.zeros(1)), (torch.ones(3), torch.ones(4))
        torch.save(values, path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        report.write_text("op,case,seed,tensor_sha256,status\nOp,case,75," + sha + ",matched\n", encoding="utf8")
        with patch.dict(os.environ, FLA_REFERENCE_CSV=str(report)), \
                patch.object(fla_oracle, "INDEX_SHA256", fla_oracle.index_digest({("Op", "case", "75"): sha})):
            torch.testing.assert_close(fla_oracle.load("Op", "case", 75), values)
            with self.assertRaises(KeyError):
                fla_oracle.load("Op", "case", 193)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "input or output changed"):
                fla_oracle.load("Op", "case", 75)
            fla_oracle.verified_index.cache_clear()
            report.write_text(report.read_text().replace("matched", "error"))
            with self.assertRaisesRegex(ValueError, "index mismatch"):
                fla_oracle.load("Op", "case", 75)

    def test_optional_slots_and_host_offsets(self):
        offsets = torch.tensor([0, 1, 2])
        args = experiment.device_inputs(type("Packed", (), {"CPU_INPUTS": (2,)}), (None, None, offsets))
        self.assertEqual(args[:2], (None, None))
        self.assertIsNot(args[2], offsets)
        self.assertTrue(torch.equal(args[2], offsets))
