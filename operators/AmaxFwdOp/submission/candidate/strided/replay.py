"""R35 base-only development replay. The first two outputs are strided views."""

import argparse
import ctypes as C
import json
from pathlib import Path
from statistics import mean
import sys

import torch
import torch_npu

from build import CASES, checked

root = Path.cwd()
sys.path[:0] = [str(root), str(root / "base/src"), str(root / "base")]
from benchmarks.ascend.timing import FLUSH_BYTES, REPEATS, WARMUP
from manifest import cases
from timer import DevTimer
from workloads.device import set_run_device


def run(slot, row, item, case, direction, timer):
    cid = row["case_id"]
    assert item["case_id"] == cid and item["params"] == json.loads(json.dumps(case.params))
    torch.manual_seed(item["seed"])
    (x,) = case.inputs
    shape, dtype = item["params"]["x"]
    assert list(x.shape) == shape and x.dtype == getattr(torch, dtype)
    assert x.is_contiguous() and x.device.type == "npu"
    dim = item["params"]["dim"]
    original = x.cpu()
    ref = original.float().amax(tuple(dim) if isinstance(dim, list) else dim).to(x.dtype)
    stride, offset, blocks = row["stride"], row["offset"], row["blocks"]
    n = x.shape[-2]
    storage = x.new_full((n * stride + 512,), -777.0)
    out = storage[offset : offset + n * stride : stride]
    assert out.stride() == (stride,) and out.storage_offset() == offset
    assert x.data_ptr() % 512 == out.data_ptr() % 512 == 0

    def launch():
        stream = torch.npu.current_stream().npu_stream
        rc = lib.call12(slot, stream, x.data_ptr(), out.data_ptr(), 0, 0, blocks, 1, 1, blocks)
        if rc:
            raise RuntimeError(f"{cid} launch failed ({rc})")
        torch.npu.synchronize()

    def verify():
        # Check the whole buffer, including padding between output elements.
        actual = storage.cpu()
        expected = torch.full_like(actual, -777.0)
        expected[offset : offset + n * stride : stride] = ref
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
        torch.testing.assert_close(x.cpu(), original, atol=0, rtol=0, equal_nan=True)

    launch()
    verify()
    print(direction, cid, "OK", "stride", stride)
    if timer is None:
        return
    record = timer.sample(launch, (), reset=lambda: storage.fill_(-777.0), name=f"{direction}/{cid}")
    verify()
    assert all(r["profile_kernel_count"] == 1 for r in record["records"])
    size = x.nbytes + n * x.element_size()
    us = record["latency_ms"] * 1000
    mbu = size / 16000 / us
    print(direction, cid, f"{us:.6f} us, MBU {mbu:.6f}%", record["samples_ms"])
    return mbu


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time", action="store_true", help="also time base in both orders")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Do not disable verification with python -O")
    set_run_device("npu")
    assert torch.npu.device_count() == 1 and "950PR" in torch.npu.get_device_name(0)
    torch.npu.set_device(0)
    assert (WARMUP, REPEATS, FLUSH_BYTES) == (3, 15, 1 << 30)
    dest = root / "r35-base"
    lib = C.CDLL(str(dest / "mini12.so"))
    lib.reg12.argtypes = [C.c_int, C.c_char_p, C.c_size_t, C.c_char_p]
    lib.call12.argtypes = [C.c_int, C.c_void_p, C.c_void_p, C.c_void_p] + [C.c_int] * 6
    blobs = []
    items = json.loads((root / "cases.json").read_bytes())
    for slot, row in enumerate(CASES):
        blob = checked((dest / (row["case_id"] + ".npubin")).read_bytes(), row["npubin"])
        blobs.append(blob)
        if lib.reg12(slot, blob, len(blob), b"_amax"):
            raise RuntimeError(f"registration failed for {row['case_id']}")
    timer = DevTimer(dest / "profiles", REPEATS) if args.time else None
    scores = []
    for direction in ["forward", "reverse"] if args.time else ["forward"]:
        manifest = cases()
        indices = range(len(CASES))
        for i in indices if direction == "forward" else reversed(indices):
            case = manifest[CASES[i]["case_id"]]
            scores.append(run(i, CASES[i], items[i], case, direction, timer))
            case._release()
    if args.time:
        print(f"Base-only development mean MBU {mean(scores):.6f}%")
