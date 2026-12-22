"""Run the original reference setup in isolation so its import filter stays local."""
from pathlib import Path
import subprocess
import sys
import unittest


class TestRoPEProbe(unittest.TestCase):
    def test_cross_and_seeding(self):
        script = """
import torch
import rope_probe as p
calls = list(p.cases(p.smoke.setup(p.smoke.ASCEND, 2)))
assert len(calls) == 7
first = p.probe(calls[0], 'cpu')
torch.randn(4096)
assert first == p.probe(calls[0], 'cpu')
assert first['diagnostic_only'] and first['shape'] == [2048, 64]
assert first['tolerance'] == {'atol': 0.001, 'rtol': 0.001}
for key in ('native_vs_cpu', 'target_rotate_cpu_tables_vs_cpu',
            'cpu_rotate_target_tables_vs_cpu', 'target_vs_cpu_rotate_target_tables'):
    assert first[key]['within_tolerance'] and first[key]['outside'] == first[key]['unequal'] == 0
from workloads.numerics import Exact
base = torch.zeros(1 << 21, dtype=torch.float16)
changed = base.clone()
changed[0], changed[-1] = .0005, .25
diff = p.difference(changed, base, Exact())
assert not diff['within_tolerance'] and diff['outside'] == 1
assert diff['unequal'] == 2 and diff['max_abs'] == .25
"""
        subprocess.run([sys.executable, "-B", "-c", script], cwd=Path(__file__).parent, check=True)


if __name__ == "__main__":
    unittest.main()
