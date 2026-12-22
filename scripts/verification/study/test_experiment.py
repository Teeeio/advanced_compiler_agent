"""CPU-only checks of the trusted runner, with a simulated device output."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import torch

from study import experiment as ex


class Buffer(torch.Tensor):
    device = SimpleNamespace(type="npu")

    def cpu(self):
        return self.as_subclass(torch.Tensor)


class Runner(unittest.TestCase):
    def test_repeat_rechecks_both_warm_kernels_after_last_event(self):
        events = []
        def inputs(case, seed):
            events.append(seed)
            return (torch.tensor([seed]),), torch.tensor([seed])

        def wrong_on_new_input(x):
            return (x + int(x.item() == 389)).as_subclass(Buffer)

        mod = SimpleNamespace(CASES={"x": {"shape": [1]}}, inputs=inputs, check=torch.testing.assert_close)
        row = dict(study=dict(calls=1))
        base = lambda x: x.as_subclass(Buffer)
        with patch.object(ex, "search", return_value=(base, wrong_on_new_input)), \
                patch.object(ex, "device_inputs", side_effect=lambda m, args: (args[0].clone(),)), \
                patch.object(ex, "interval", side_effect=lambda *_: events.append("event") or 1), \
                patch.object(torch, "npu", SimpleNamespace(synchronize=lambda: None), create=True):
            with self.assertRaises(AssertionError):
                ex.compare(mod, "x", row, repeat=True)
        self.assertEqual(events, [193] + ["event"] * 12 + [389])
        self.assertEqual(row["cpu_check"], "failed")

    def test_fp8_input_mutation_checks_raw_bytes(self):
        module = SimpleNamespace(check=torch.testing.assert_close)
        original = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn)
        actual = original.clone()
        expected = torch.ones(2)

        def run():
            ex.validate(module, lambda _: expected.as_subclass(Buffer), (actual,), (original,), expected)

        run()
        actual.view(torch.uint8)[0] = 128  # negative zero
        with self.assertRaisesRegex(ValueError, "input modified"):
            run()

    def test_write_only_output_and_input_tail(self):
        module = SimpleNamespace(OUT_INDEX=0, check=torch.testing.assert_close)
        inputs = torch.zeros(2), torch.arange(7)
        args = inputs[0].clone().as_subclass(Buffer), inputs[1].clone()
        expected = torch.ones(2)
        with patch.object(ex, "CHECK_ELEMENTS", 3):
            def fill(out, x):
                self.assertTrue(torch.isnan(out).all())
                return out.fill_(1)

            ex.validate(module, fill, args, inputs, expected)
            with self.assertRaisesRegex(ValueError, "caller output"):
                ex.validate(module, lambda o, x: fill(o, x).clone(), args, inputs, expected)
            with self.assertRaises(AssertionError):
                ex.validate(module, lambda o, x: o, args, inputs, expected)
            args[1][-1] += 1
            with self.assertRaisesRegex(ValueError, "input modified"):
                ex.validate(module, fill, args, inputs, expected)

    def test_old_weights_released_even_when_variant_fails(self):
        previous = []

        def copy_inputs(module, inputs):
            self.assertTrue(all(ref() is None for ref in previous))
            weight = torch.ones(1)
            previous.append(weakref.ref(weight))
            return (weight,)

        def build(case, name):
            if name == "bad":
                raise ValueError("rejected")
            return lambda x: x

        module = SimpleNamespace(inputs=lambda *_: ((), None), variants=lambda _: ("base", "bad", "alt"), build=build)
        row = {"study": {"calls": 1, "rejected": {}}}
        with patch.object(ex, "device_inputs", copy_inputs), patch.object(ex, "validate", lambda *_: None), \
                patch.object(torch, "npu", SimpleNamespace(synchronize=lambda: None), create=True), \
                patch.object(ex, "interval", return_value=1):
            ex.search(module, "case", row)
        self.assertEqual(len(previous), 4)
        self.assertEqual(row["study"]["rejected"], {"bad": "ValueError"})
