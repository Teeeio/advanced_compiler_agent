"""Bind the captured FLA output and its exact inputs to the reviewed 910 study."""
import csv
from functools import cache
import hashlib
import io
import os
from pathlib import Path


INDEX_SHA256 = "af2538dfbc00f9a039de533a9ff861cbb6686a2e44467d33011e7b2054d12768"


def index_digest(index):
    rows = (" ".join((*key, index[key])) for key in sorted(index))
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


@cache
def verified_index(paths):
    index = {}
    for path in paths:
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["status"] == "matched":
                    key = row["op"], row["case"], row["seed"]
                    if key in index:
                        raise ValueError("duplicate FLA capture")
                    index[key] = path, row["tensor_sha256"]
    if index_digest({k: v[1] for k, v in index.items()}) != INDEX_SHA256:
        raise ValueError("FLA verification index mismatch")
    return index


def load(op, case, seed):
    import torch

    paths = tuple(map(Path, os.environ["FLA_REFERENCE_CSV"].split(os.pathsep)))
    report, digest = verified_index(paths)[op, case, str(seed)]
    path = report.with_suffix(".tensors") / f"{op}-{case}-{seed}.pt"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("FLA input or output changed")
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
