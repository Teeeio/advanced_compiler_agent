"""Pure-Python contract and row-mapping tests for ``decode_schedule``.

The production helper is loaded by file path so importing this test does not
load the transform package initializer (which imports torch) or any NPU
runtime.  Only the standard library is imported.
"""

import importlib.util
import sys
import unittest
from pathlib import Path

_HELPER_PATH = (
    Path(__file__).resolve().parents[2]
    / "src/tileops/kernels/ascend/transform/hadamard_schedule.py"
)


def _load_decode_schedule():
    spec = importlib.util.spec_from_file_location(
        "_hadamard_schedule_under_test", _HELPER_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {_HELPER_PATH}")
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module.decode_schedule


decode_schedule = _load_decode_schedule()

_KNOWN_RESULTS = {
    1: (32, 0),
    17: (22, 20),
    21: (22, 20),
    28: (28, 8),
    32: (32, 0),
    33: (22, 20),
    64: (22, 20),
}


class DecodeScheduleContractTest(unittest.TestCase):
    def test_rows_64_blocks_1_to_64_invariants(self):
        for blocks in range(1, 65):
            with self.subTest(blocks=blocks):
                pair_tiles, tail_rows = decode_schedule(64, blocks)
                self.assertIs(type(pair_tiles), int)
                self.assertIs(type(tail_rows), int)
                self.assertGreater(pair_tiles, 0)
                self.assertGreaterEqual(tail_rows, 0)
                self.assertLessEqual(tail_rows, pair_tiles)
                self.assertEqual(2 * pair_tiles + tail_rows, 64)

    def test_known_block_results(self):
        for blocks, expected in _KNOWN_RESULTS.items():
            with self.subTest(blocks=blocks):
                self.assertEqual(decode_schedule(64, blocks), expected)

    def test_minimal_valid_rows(self):
        for blocks in (1, 28, 64):
            with self.subTest(blocks=blocks):
                self.assertEqual(decode_schedule(2, blocks), (1, 0))
                self.assertEqual(decode_schedule(3, blocks), (1, 1))
        self.assertEqual(decode_schedule(4, 1), (2, 0))
        self.assertEqual(decode_schedule(5, 1), (2, 1))

    def test_invalid_integer_values_raise_value_error(self):
        for rows in (1, 0, -1, -64):
            with self.subTest(rows=rows):
                with self.assertRaisesRegex(ValueError, "rows"):
                    decode_schedule(rows, 28)
        for blocks in (0, -1, -28):
            with self.subTest(blocks=blocks):
                with self.assertRaisesRegex(ValueError, "block count"):
                    decode_schedule(64, blocks)

    def test_non_integer_values_raise_type_error(self):
        bad_values = (True, False, 64.0, 1.5, "64", "", None, [64], (64,))
        for value in bad_values:
            with self.subTest(argument="rows", value=value):
                with self.assertRaisesRegex(TypeError, "rows"):
                    decode_schedule(value, 28)
            with self.subTest(argument="blocks", value=value):
                with self.assertRaisesRegex(TypeError, "blocks"):
                    decode_schedule(64, value)

    def test_persistent_assignment_and_row_writes(self):
        for blocks in range(1, 65):
            with self.subTest(blocks=blocks):
                pair_tiles, tail_rows = decode_schedule(64, blocks)
                tiles_by_block = [
                    [tile for tile in range(pair_tiles) if tile % blocks == bx]
                    for bx in range(blocks)
                ]
                flat_tiles = [tile for tiles in tiles_by_block for tile in tiles]
                self.assertEqual(len(flat_tiles), pair_tiles)
                self.assertEqual(sorted(flat_tiles), list(range(pair_tiles)))

                owners = {}
                block_row_counts = [0] * blocks
                for bx, tiles in enumerate(tiles_by_block):
                    for tile in tiles:
                        rows = [2 * tile, 2 * tile + 1]
                        if tile < tail_rows:
                            rows.append(2 * pair_tiles + tile)
                        block_row_counts[bx] += len(rows)
                        for row in rows:
                            self.assertGreaterEqual(row, 0)
                            self.assertLess(row, 64)
                            owners.setdefault(row, []).append((bx, tile))

                self.assertEqual(sorted(owners), list(range(64)))
                for row, entries in owners.items():
                    self.assertEqual(len(entries), 1, f"row {row} written by {entries}")
                    self.assertEqual(len({bx for bx, _ in entries}), 1)

                for bx, count in enumerate(block_row_counts):
                    if tiles_by_block[bx]:
                        self.assertGreaterEqual(count, 2)
                    else:
                        self.assertEqual(count, 0)


if __name__ == "__main__":
    unittest.main()
