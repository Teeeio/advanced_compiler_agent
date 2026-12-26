"""Async-VF-call variant of the B2 wrapper for GLARecurrentFwdOp
(new gate ``TILEOPS_GLA_VFASYNC``, default 0).

Copy-on-write wrapper around the current default ``AscendGLADecodeBf16b2Kernel``:
it builds the *same* bf16 B2 SIMD body (8 vector instructions/state row), but
rewrites the generated AscendC through the official TileLang Ascend postproc hook
``tilelang.ascend.callback.register_ascend_postproc`` so every generated
``__simd_vf__`` helper call

    main_kernel_simd_vf_N(captures...);

becomes

    asc_vf_call<main_kernel_simd_vf_N>(captures...);

Rationale (CANN 9.2.0): ``asc_vf_call`` is a generic template
(``.../asc/include/utils/base/helpers.h``) and CANN itself calls ``__simd_vf__``
helpers through it (e.g. ``ops_cv/ascendc/rotated_box_encode/arch35/rotated_box_encode_kernel.h``:
"All three are fp32-only __simd_vf__ functions invoked via asc_vf_call").
TileLang's codegen only uses ``asc_vf_call`` for SIMT_VF; SIMD_VF is emitted as a
plain synchronous call.  ``asc_vf_call`` dispatches the vector function
asynchronously relative to the scalar pipe ("asc_vf_call is synchronized with the
AIV pipeline at the task-wave boundary"), so the existing V_S / V_MTE3 pipe flags
become the join points and the scalar can queue the next MTE2/MTE3 work while the
VF runs.  Arithmetic, UB layout, store policy and numerics are unchanged from B2.

IMPORTANT: the TileLang kernel cache key is derived from the TIR prim_func, not
from the generated source, so a fresh ``TILELANG_CACHE_DIR`` is required for A/B
runs of this variant (otherwise the previously compiled synchronous bf16b2 binary
is returned and the rewrite never happens).  Do not flip this default on without
handling that cache-key caveat.

Routing: only batch=1/heads=64 (the single b1 shape with 2 heads on 8 of
the 56 blocks); all other shapes are refused and use ascend-glabf16b2.

Nothing here runs unless ``TILEOPS_GLA_VFASYNC=1`` (see the end of
``tileops/kernels/ascend/__init__.py``); all default files and gates are untouched.
"""

import re
from typing import ClassVar, Optional

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.linear_attention import gla_decode  # noqa: F401
from tileops.kernels.ascend.linear_attention.gla_decode_bf16b2 import (
    AscendGLADecodeBf16b2Kernel,
)
from tileops.kernels.linear_attention.call_spec import GLADecodeCall

__all__ = ["AscendGLADecodeBf16b2aKernel", "vf_async_postproc"]

_SIMD_VF_CALL = re.compile(r"^(\s*)(\w+_simd_vf_\d+)\((.*)\);\s*$", re.M)
_SIMD_VF_DEF = re.compile(r"__simd_vf__ inline void (\w+)\s*\(")


def vf_async_postproc(code, target):
    """Rewrite ``helper(args);`` calls to ``asc_vf_call<helper>(args);``."""
    names = set(_SIMD_VF_DEF.findall(code))
    if not names:
        return code

    def _repl(m):
        if m.group(2) in names:
            return "%sasc_vf_call<%s>(%s);" % (m.group(1), m.group(2), m.group(3))
        return m.group(0)

    out = _SIMD_VF_CALL.sub(_repl, code)
    n = sum(1 for m in _SIMD_VF_CALL.finditer(code) if m.group(2) in names)
    if n:
        print("[vfasync] asc_vf_call rewrote %d simd_vf call(s): %s"
              % (n, ", ".join(sorted(names))), flush=True)
    return out


def _register_postproc():
    from tilelang.ascend.callback import register_ascend_postproc

    register_ascend_postproc(vf_async_postproc, override=True)


_register_postproc()


class AscendGLADecodeBf16b2aKernel(AscendGLADecodeBf16b2Kernel):
    """B2 kernel whose SIMD VF helpers are dispatched via ``asc_vf_call``."""

    preferred_over: ClassVar[frozenset[str]] = frozenset(
        {"ascend-glabf16b2", "ascend-glabf16", "ascend-glal2", "ascend"}
    )

    @classmethod
    def refusal(cls, call: GLADecodeCall) -> Optional[str]:
        # A/B/A: only b1-h64 gains (+3.7pp in a 15-repeat focused window;
        # b1-h64 is the only b1 shape whose 64 heads need 2 heads on 8 of the
        # 56 blocks).  Every other shape was neutral or slower, so the gate is
        # safe to flip: other shapes fall back to ascend-glabf16b2.
        reason = super().refusal(call)
        if reason is not None:
            return reason
        if not (call.batch == 1 and call.heads == 64):
            return "gla vfasync (asc_vf_call) candidate is routed for b1-h64 only"
        return None


register_kernel_type("GLARecurrentFwdOp", "ascend-glabf16b2a", AscendGLADecodeBf16b2aKernel)
