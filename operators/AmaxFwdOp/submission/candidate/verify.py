"""Fail on unavailable hardware, wrong compiler, missing artifacts or any wrong value."""

import hashlib
import json
import os
from pathlib import Path
import sys

import torch
import torch_npu
import triton

from amax import AmaxFwdOp


def verify(op, x, expected, dst, name):
    # A compile-only/no-op launcher leaves this sentinel in every output slot.
    out = torch.full(expected.shape, -777., device=x.device, dtype=x.dtype)
    actual = op(x, out=out)
    torch.npu.synchronize()
    compiled = op.compiled
    if compiled.metadata.target != target:
        raise RuntimeError(f"unexpected compiled target {compiled.metadata.target}")
    got = actual.cpu()
    torch.save((got, expected), dst / f"{name}.pt")
    torch.testing.assert_close(got, expected, atol=0, rtol=0, equal_nan=True)
    return dict(check=name, kernel_hash=compiled.hash, checked=got.numel(),
                nan_count=int(got.isnan().sum()), max_abs_err=0.0)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if not torch.npu.is_available() or torch.npu.device_count() != 1:
        raise RuntimeError("expected one visible Ascend 950PR NPU")
    torch.npu.set_device(0)
    device = torch.npu.get_device_name(0)
    target = triton.runtime.driver.active.get_current_target()
    info = dict(device=device, backend=target.backend, arch=target.arch,
                torch=torch.__version__, torch_npu=torch_npu.__version__,
                python=sys.version, triton=triton.__version__, triton_file=triton.__file__,
                env={k: os.environ.get(k) for k in (
                    "TRITON_BACKEND", "OPENTILE_TARGET", "TRITON_ASCEND_ARCH",
                    "TRITON_COMPILE_ONLY", "OPENTILE_COMPILE_ONLY", "TRITON_INTERPRET")})
    print(json.dumps(info), flush=True)
    (root / "environment.json").write_text(json.dumps(info, indent=2))
    if "950PR" not in device or target.backend != "opentile_ascend" or target.arch != device:
        raise RuntimeError("expected OpenTile Ascend target matching the 950PR device")

    cases = json.loads(Path("cases.json").read_text())
    if len({c["case_id"] for c in cases}) != 5:
        raise ValueError("expected the five distinct AmaxFwdOp workloads")
    with (root / "results.jsonl").open("x") as log:
        for case in cases:
            cid = case["case_id"]
            dst = root / cid
            dst.mkdir()
            print("RUN", cid, flush=True)
            params = case["params"]
            shape, dtype_name = params["x"]
            dtype = getattr(torch, dtype_name)
            op = AmaxFwdOp(params["dim"], params["keepdim"])
            torch.manual_seed(case["seed"])
            x = torch.randn(shape, device="npu").to(dtype)
            ref = torch.amax(x.cpu().float(), dim=op.dim).to(dtype)
            if [list(ref.shape), dtype_name] != params["output"]:
                raise ValueError("declared output does not match the reference")
            checks = [verify(op, x, ref, dst, "random")]
            hashes = {}
            for stage in ("ttir", "opentile", "opentileir", "npubin"):
                data = op.compiled.asm[stage]
                if isinstance(data, str):
                    data = data.encode()
                if not data or data == bytes(1):
                    raise RuntimeError(f"missing or placeholder stage {stage}")
                (dst / f"amax.{stage}").write_bytes(data)
                hashes[stage] = hashlib.sha256(data).hexdigest()

            # Same special values as the project's check_edges, in the final plane.
            z = -torch.rand(shape).to(dtype)
            rows = z if z.ndim == 2 else z[-1]
            rows[:6, -1] = torch.tensor([float("nan"), -float("nan"), float("inf"),
                                         -0., 2., torch.finfo(dtype).max], dtype=dtype)
            if z.ndim == 3:
                for i in range(z.shape[0]):
                    z[i, 6 + i, i] = 10 + i
            ref = torch.amax(z, dim=op.dim)
            checks.append(verify(op, z.npu(), ref, dst, "edges"))
            if checks[0]["kernel_hash"] != checks[1]["kernel_hash"]:
                raise RuntimeError("edge check used a different kernel")
            row = dict(**case, status="precision_pass", backend=target.backend,
                       arch=target.arch, checks=checks, stage_sha256=hashes)
            print(json.dumps(row), file=log, flush=True)
            print("PASS", cid, checks, flush=True)
    print("AMAX_PRECISION_PASS cases=5 launches=10 backend=opentile_ascend", flush=True)
