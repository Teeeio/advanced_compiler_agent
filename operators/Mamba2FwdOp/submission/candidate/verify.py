"""Explicitly authorized, correctness-only replay. Import and --help do not use NPU."""
import argparse
import ast
import ctypes
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--physical-device', required=True, type=int)
    p.add_argument('--reserved-until', required=True, type=int)
    p.add_argument('--registered', action='store_true', required=True)
    p.add_argument('--reference-file', required=True, type=Path)
    p.add_argument('--variant', choices=('baseline', 'scan_tri128'), default='baseline')
    a = p.parse_args()
    if a.physical_device < 0 or os.environ.get('ASCEND_RT_VISIBLE_DEVICES') != str(a.physical_device):
        raise RuntimeError('Set ASCEND_RT_VISIBLE_DEVICES to the explicitly registered physical device.')
    if a.reserved_until - time.time() < 10:
        raise RuntimeError('Reservation expired or ending.')
    signal.alarm(int(a.reserved_until - time.time()))
    root = Path(__file__).resolve().parent
    src = a.reference_file.read_bytes()
    prov = json.loads((root / 'provenance.json').read_text())
    blob = hashlib.sha1(b'blob ' + str(len(src)).encode() + b'\0' + src).hexdigest()
    if blob != prov['original_reference_git_blob']:
        raise RuntimeError('Reference source does not match the archived Git blob.')
    ref = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'mamba2_fwd_ref')
    acl = ctypes.CDLL('libascendcl.so')
    physical = ctypes.c_int(-1)
    if acl.aclrtGetPhyDevIdByUserDevId(0, ctypes.byref(physical)) != 0 or physical.value != a.physical_device:
        raise RuntimeError('Logical device 0 does not map to the authorized physical device.')
    import torch
    import torch.nn.functional as F
    import torch_npu
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    sys.path.insert(0, str(root / 'variants/current'))
    if a.variant == 'baseline':
        from mamba2_weighted_t128 import Mamba2FwdOp
    else:
        from mamba2_scan_tri128 import Mamba2FwdOp
    scope = dict(torch=torch, F=F)
    exec(compile(ast.Module(body=[ref], type_ignores=[]), 'pinned_reference', 'exec'), scope)
    cases = json.loads((root / 'cases.json').read_text())
    for cid, case in cases.items():
        if time.time() >= a.reserved_until:
            raise RuntimeError('Reservation expired.')
        torch.manual_seed(case['seed'])
        torch.npu.manual_seed(case['seed'])
        params = case['params']
        values = [None if params.get(k) is None else torch.randn(params[k][0], device='npu:0').to(getattr(torch, params[k][1]))
                  for k in ('x', 'dt', 'A', 'B', 'C', 'dt_bias', 'initial_states')]
        x, dt, decay, b, c, bias, initial = values
        inputs = [x * .1, dt * .5, -decay.abs(), b * .1, c * .1,
                  None if bias is None else bias * .1, None if initial is None else initial * .1]
        expected = scope['mamba2_fwd_ref'](*inputs[:5], inputs[5], params['chunk_size'], params['dt_softplus'], inputs[6])
        actual = Mamba2FwdOp(params['chunk_size'], params['dt_softplus'])(*inputs)
        torch.npu.synchronize()
        stats = {}
        for label, got, want in zip(('y', 'final_states'), actual, expected):
            got, want = got.cpu(), want.cpu()
            atol = .01 if params['x'][1] == 'float16' else .02
            failed = int((~torch.isclose(got, want, atol=atol, rtol=.001)).sum())
            finite = bool(torch.isfinite(got).all())
            stats[label] = dict(failed=failed, finite=finite, max_abs=float((got-want).abs().max()))
            if failed or not finite:
                raise RuntimeError(json.dumps(dict(case_id=cid, output=label, correctness=stats[label])))
        print(json.dumps(dict(case_id=cid, variant=a.variant, status='verified', correctness=stats)), flush=True)
        del actual, expected, inputs, values
        torch.npu.empty_cache()


if __name__ == '__main__':
    try:
        main()
    finally:
        if hasattr(signal, 'alarm'):
            signal.alarm(0)
