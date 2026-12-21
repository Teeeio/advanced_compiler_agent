"""Offline workload, wrapper and address checks. No TileLang compiler or NPU required."""

import json
import sys
import unittest
from contextlib import nullcontext
from math import prod
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from . import add
else:
    import add


class AddTest(unittest.TestCase):
    def test_delivery_cases(self):
        root = Path(__file__).resolve().parents[3]
        data = json.loads((root / "operators/AddFwdOp/perf/per_case.json").read_text(encoding="utf8"))
        self.assertEqual(list(add.CASES), [row["case"] for row in data["cases"]])
        self.assertEqual(json.loads(json.dumps(add.CASES)), add.CASES)
        for case, cfg in add.CASES.items():
            if case.startswith("cnn-"):
                self.assertEqual(list(add.variants(case)), ["torch_broadcast", "torch_materialize"])
                self.assertEqual(cfg["backend"], "torch")
            else:
                self.assertEqual(list(add.variants(case)), ["tl_ub2048", "tl_ub4096", "tl_ub1024"])
                self.assertEqual(cfg["backend"], "tilelang")
        with self.assertRaises(ValueError):
            add.build("cnn-feat-broadcast-fp32", "tl_ub2048")

    def test_every_tile_address_and_barrier(self):
        # Execute the actual Python DSL body with integer pid/vid and trace all copy addresses.
        class Buffer:
            def __init__(self, name):
                self.name = name

            def __getitem__(self, index):
                return (self.name, *index)

        trace = []
        grids = set()

        def kernel(count, is_npu):
            grids.add((count, is_npu))
            return nullcontext(divmod(lane, 2))

        language = SimpleNamespace(
            prim_func=lambda f: f, Tensor=lambda shape, kind: (shape, kind),
            Kernel=kernel, Scope=lambda _: nullcontext(), alloc_ub=lambda shape, kind: None,
            copy=lambda src, dst: trace.append(src or dst),
            barrier_all=lambda: trace.append("barrier"),
            tile=SimpleNamespace(add=lambda *args: trace.append("add")),
        )
        tl = SimpleNamespace(jit=lambda out_idx: lambda factory: factory, language=language)
        buffers = [Buffer(tag) for tag in "ABC"]
        with patch.dict(sys.modules, {"tilelang": tl, "tilelang.language": language}):
            for case, cfg in add.CASES.items():
                if cfg["backend"] != "tilelang":
                    continue
                a, b = prod(cfg["shape"]), prod(cfg["other_shape"])
                for name, width in add._BLOCKS.items():
                    with self.subTest(case=case, variant=name):
                        self.assertEqual(a % (2 * width), 0)
                        main = add._compile(a // 4096, b // 4096, cfg["dtype"], width)
                        grids.clear()
                        for lane in range(a // width):
                            trace.clear()
                            main(*buffers)
                            r, j = divmod(lane * width, 4096)
                            self.assertEqual(trace, [
                                ("A", r, j), ("B", r if a == b else 0, j),
                                "barrier", "add", "barrier", ("C", r, j),
                            ])
                        self.assertEqual(grids, {(a // (2 * width), True)})

    def test_cpu_inputs_views_and_broadcasts(self):
        import torch

        # Only replace the compiled kernel here. Exercise both torch controls as written.
        def cpu_kernel(rows, other_rows, dtype, block):
            def call(x, y):
                self.assertEqual(tuple(x.shape), (rows, 4096))
                self.assertEqual(tuple(y.shape), (other_rows, 4096))
                return x + y
            return call

        with patch.object(add, "_compile", cpu_kernel):
            for case, cfg in add.CASES.items():
                with self.subTest(case=case):
                    args, expected = add.inputs(case, seed=75)
                    self.assertEqual(list(args[0].shape), cfg["shape"])
                    self.assertEqual(list(args[1].shape), cfg["other_shape"])
                    self.assertEqual(expected.dtype, getattr(torch, cfg["dtype"]))
                    for name in add.variants(case):
                        add.check(add.build(case, name)(*args), expected)
        for invalid in (torch.ones(2), torch.zeros(1), torch.zeros(2).half()):
            with self.assertRaises(AssertionError):
                add.check(invalid, torch.zeros(2))


if __name__ == "__main__":
    unittest.main()
