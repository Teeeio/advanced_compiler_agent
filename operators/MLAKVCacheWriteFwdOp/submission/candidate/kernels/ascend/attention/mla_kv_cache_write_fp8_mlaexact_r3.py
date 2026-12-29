"""R3: the Markstein FP8 image with its staged payload double-buffered (VERS=2 only).

Round-3 scan on ds-v3-fp8-rope (4096 tokens, 56 blocks, 32-row steps, 1 GiB read-flush,
same-window A/B/A, card 5) left exactly one semantics-preserving win on the table:
the round-2 Markstein image reads 12.76-12.86 us with one staged payload version and
12.43 us with two, all five samples of the winning arm below every sample of the
control.  That is the ``TILEOPS_W4_MLA_VERS=2`` buffer annotation the base kernel
already carries, applied to this image alone, so the 16-bit and non-Markstein cases keep
their round-2 behavior.

Everything else this round was measured and left out:

* Double-buffering ``codes`` and ``cos_sin`` as well (so the next step's quant does not
  wait for the previous step's store) was slower: 12.43 -> 12.87-13.25 us.  The extra UB
  and barriers cost more than the store drain they hide.
* 16-row steps were slower (12.96 us); 64-row steps need 209 KB with the double buffer
  and 136 KB without, and whether they compile or not they were slower (13.38 us with
  one version).  A 64-row step with both buffers plus codes/cos_sin versions exceeds the
  vector unit's memory (Z3 reports -33924 bytes).
* The quant shortcut that drops the two ``-0.0`` selects and the NaN select and restores
  the sign from ``q0`` at the encoded byte (17 -> 13 vector instructions per chunk) was
  byte-identical on the two official FP8 cases but wrong on the documented contract:
  the probe shows ``vmul`` canonicalises a NaN, so a negative NaN loses its sign, and a
  negative scale with an exact-zero quotient (``-0.0 / -0.75``) sign-flips.  Rejected.
* The cos/sin gather batching was already measured negative in the rope2d record
  (12-21) and the free-gather upper bound is only ~0.9 us; not repeated.

Gate: ``TILEOPS_MLA_FP8_MLAEXACT_R3=0`` reverts to the round-2 Markstein image.
"""

import os
from typing import ClassVar

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.attention.mla_kv_cache_write import (
    _DEFAULT_SPLIT,
    _DEFAULT_STORE_MODE,
    _LOAD_L2_ENV,
    _LOAD_L2_NOTALLOC,
    _ROPE_RUN_ENV,
    _ROWS,
    _ROWS_FP8,
    _SPLIT_ENV,
    _STORE_ENV,
    _STORE_L2_ENV,
    _STORE_L2_WRITE_BACK,
    _THREADS,
    _vector_blocks,
)
from tileops.kernels.ascend.attention.mla_kv_cache_write_fp8_mlaexact import (
    AscendMLAKVCacheWriteFp8MlaExactKernel,
    _mla_cache_write_fp8_mlaexact_kernel,
)
from tileops.kernels.attention.call_spec import MLAKVCacheWriteCall
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendMLAKVCacheWriteFp8MlaExactR3Kernel"]

_GATE_ENV = "TILEOPS_MLA_FP8_MLAEXACT_R3"
# The double-buffered staged payload is the only difference from the round-2 image; the
# remaining settings keep the round-2 defaults so the two images differ in one thing.
_VERS = 2


def _enabled() -> bool:
    return os.environ.get(_GATE_ENV, "1").strip().lower() not in ("", "0")


class AscendMLAKVCacheWriteFp8MlaExactR3Kernel(AscendMLAKVCacheWriteFp8MlaExactKernel):
    """Aligned FP8 MLA cache write: Markstein division with a double-buffered staged payload."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None
    preferred_over = frozenset(
        {"ascend", "ascend-mla-fp8-simd", "ascend-mla-fp8-fastdiv", "ascend-mla-fp8-mlaexact"}
    )

    @classmethod
    def refusal(cls, call: MLAKVCacheWriteCall) -> str | None:
        if not _enabled():
            return f"{_GATE_ENV} is off; the round-2 Markstein image serves"
        return AscendMLAKVCacheWriteFp8MlaExactKernel.refusal(call)

    def __init__(self, call: MLAKVCacheWriteCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        Kernel.__init__(self, device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.quantized = True
        self.rope = call.fuse_rope and call.rope_dim > 0
        self.physical_tokens = call.physical_tokens
        self.row_width = call.row_width
        self._run = _mla_cache_write_fp8_mlaexact_kernel(
            call.latent_dim,
            call.rope_dim,
            call.physical_tokens,
            self.dtype_to_str(call.dtype),
            self.dtype_to_str(call.cache_dtype),
            call.rope_layout if call.fuse_rope else None,
            self.dtype_to_str(call.cos_sin_dtype) if call.fuse_rope else None,
            call.max_position if call.fuse_rope else 0,
            _ROWS or _ROWS_FP8,
            _THREADS,
            _vector_blocks(),
            os.environ.get(_ROPE_RUN_ENV, "") == "1",
            os.environ.get(_STORE_ENV, "") or _DEFAULT_STORE_MODE,
            os.environ.get(_SPLIT_ENV, "") or _DEFAULT_SPLIT,
            _VERS,
            int(os.environ.get(_STORE_L2_ENV, "") or _STORE_L2_WRITE_BACK),
            int(os.environ.get(_LOAD_L2_ENV, "") or _LOAD_L2_NOTALLOC),
        )


register_kernel_type(
    "MLAKVCacheWriteFwdOp", "ascend-mla-fp8-mlaexact-r3", AscendMLAKVCacheWriteFp8MlaExactR3Kernel
)
