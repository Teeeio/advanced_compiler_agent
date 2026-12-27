"""Async-VF-call variant of the B2 wrapper for GLARecurrentFwdOp
(shared gate ``TILEOPS_GLA_VFASYNC``, flipped to default 1 by
``kernels/ascend/__init__.py`` on 2026-12-24; new default-0 gate
``TILEOPS_GLA_VFASYNC_ALL`` widens routing to all batch=1 heads).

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

Routing: batch=1/heads=64 is always accepted (2026-12-24).  The new
``TILEOPS_GLA_VFASYNC_ALL`` gate (default 0) widens it to every batch=1 head count
(h8/h16/h32/h48/h64); batch>1 (b8-h32/h48/h64) is still refused and keeps using
ascend-glabf16b2.  The gate is read at refusal time, so it can be enabled per
process without touching the shared ``kernels/ascend/__init__.py`` defaults.
NOTE: import of this module registers the postproc below for every kernel compiled
afterwards in the same process, so a fresh ``TILELANG_CACHE_DIR`` is still needed
for a clean A/B (the b2/b2a TIR cache key is identical).

Nothing here runs unless ``TILEOPS_GLA_VFASYNC=1`` (see the end of
``tileops/kernels/ascend/__init__.py``); all default files and gates are untouched.
"""

import os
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


_VFASYNC_ALL_TRUE = frozenset(("1", "true", "yes", "on"))


def vfasync_all_enabled() -> bool:
    """New default-0 gate: allow every batch=1 head count, not just h64."""
    return os.environ.get("TILEOPS_GLA_VFASYNC_ALL", "0").strip().lower() in _VFASYNC_ALL_TRUE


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
        # 2026-12-24: A/B/A showed a stable +3.7pp only for b1-h64 (64 heads on
        # 56 blocks: 8 blocks run 2 heads, so the async VF can overlap the 2nd
        # head's load with the 1st head's VF).  b1-h8/h16/h32/h48 are one head
        # per block with no next unit to overlap and measured neutral/slower.
        # 2026-12-27: the new default-0 gate TILEOPS_GLA_VFASYNC_ALL widens the
        # candidate to every batch=1 head count; batch>1 (b8) is always refused
        # and keeps ascend-glabf16b2.
        reason = super().refusal(call)
        if reason is not None:
            return reason
        if call.batch != 1:
            return "gla vfasync (asc_vf_call) candidate covers batch=1 only"
        if call.heads == 64 or vfasync_all_enabled():
            return None
        return (
            "gla vfasync (asc_vf_call) candidate is routed for b1-h64 only "
            "(set TILEOPS_GLA_VFASYNC_ALL=1 for all batch=1 heads)"
        )


register_kernel_type("GLARecurrentFwdOp", "ascend-glabf16b2a", AscendGLADecodeBf16b2aKernel)
