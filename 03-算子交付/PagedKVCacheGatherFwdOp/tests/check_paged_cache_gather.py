"""Correctness of PagedKVCacheGatherFwdOp on every manifest workload row (Ascend 950).

For each of the 7 manifest cases, build the workload wrapper, generate its seeded inputs,
run the independent reference and the Ascend op, and compare bit-exact (the workload
declares ``Exact(rtol=0, atol=0)``). The FP8 rows are gathered on CPU: the reference's
advanced indexing ``cache.flatten(0,1)[slots]`` hits ``aclnnIndex``'s missing FP8 support
on this runtime, while CPU indexing of ``float8_e4m3fn`` is exact (verified).

Usage:  CARD=6 bash work/perf/run.sh python work/perf/check_paged_cache_gather.py
"""
import argparse
import sys
import traceback

import torch

torch.npu  # noqa: B018
import torch_npu  # noqa: F401,E402

from workloads.device import set_run_device  # noqa: E402


def ref_on_cpu(dst, cache, block_table, cu_seq_lens, seq_starts=None, scale=None):
    """Byte-for-byte mirror of ``PagedKVCacheGatherWorkload.ref_program`` on CPU tensors."""
    c = cache.cpu()
    bt = block_table.cpu()
    cu = cu_seq_lens.cpu()
    st = seq_starts.cpu() if seq_starts is not None else None
    sc = scale.cpu() if scale is not None else None
    offsets = cu.tolist()
    starts = st.tolist() if st is not None else [0] * (len(offsets) - 1)
    slots = []
    for b, (begin, end) in enumerate(zip(offsets, offsets[1:])):
        positions = torch.arange(starts[b], starts[b] + end - begin, device=c.device)
        slots.append(bt[b, positions // c.shape[1]].long() * c.shape[1] + positions % c.shape[1])
    if dst.numel() == 0:
        return torch.empty_like(dst)
    rows = c.flatten(0, 1)[torch.cat(slots)]
    if sc is not None:
        rows = rows.float() * sc
    return rows.to(dst.dtype).to(dst.device)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="", help="manifest label; empty = every row")
    args = ap.parse_args()

    set_run_device("npu")
    from tileops.manifest.primitives import WORKLOAD_SEED
    from tileops.ops import PagedKVCacheGatherFwdOp
    from workloads.attention.paged_cache_gather import PagedKVCacheGatherCall

    import bench_manifest as bm

    print(f"WORKLOAD_SEED={WORKLOAD_SEED}", flush=True)
    rows = []
    for row, dtype_case, call in bm.cases_of("PagedKVCacheGatherFwdOp"):
        label = row["label"]
        if args.case and label != args.case:
            continue
        tag = f"{label}/{'-'.join(dtype_case.values()) or 'default'}"
        try:
            wl = PagedKVCacheGatherCall(call)
            op = PagedKVCacheGatherFwdOp(**wl.arguments())
            inputs = wl.gen_inputs()
            fp8 = wl.dtype == torch.float8_e4m3fn
            if fp8:
                expected = ref_on_cpu(*inputs)
            else:
                expected = wl.ref_program(*inputs)
            op(*inputs)
            actual = inputs[0]
            exact = torch.equal(actual, expected)
            max_abs = (actual.float() - expected.float()).abs().max().item() if not exact else 0.0
            ndiff = int((actual.view(torch.int32) != expected.view(torch.int32)).sum().item()) if not exact else 0
            print(f"{'ok' if exact else 'FAIL'}  {tag}  exact={exact} max_abs={max_abs:.3e} ndiff={ndiff}", flush=True)
            rows.append({"case": tag, "status": "ok" if exact else "failed", "max_abs_err": max_abs})
        except Exception:  # noqa: BLE001
            print(f"EXC   {tag}", flush=True)
            traceback.print_exc()
            rows.append({"case": tag, "status": "failed", "error": traceback.format_exc(limit=3)})
        finally:
            import gc
            gc.collect()
            torch.npu.empty_cache()

    ok = sum(1 for r in rows if r["status"] == "ok")
    print(f"\nsummary: ok={ok}/{len(rows)}", flush=True)
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
