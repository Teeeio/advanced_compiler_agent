"""Bound the de-page fallback's v35 L1 pipeline versions to its 3-stage loop.

The de-page fallback of ``GQAPagedFwdOp`` (fused RoPE or a page size that does not divide
the key tile) delegates to ``gqa_varlen_v16_overlap``'s "v19" image.  Under the shipped
``CVGQA_VARLEN_IMPL=v37p`` default that image is ``gqa_varlen_v35.AscendGQAVarlenFwdKernel``
with ``frozen_ref=True``, whose main loop is ``T.Pipelined(num_stages=3, ...)`` but whose
L1 version counts come from the module-level ``CVGQA_V35_KL1`` / ``CVGQA_V35_VL1`` env
defaults the router sets for the *paged-direct* v35p image: 5 and 7.

That combination is a data race in the de-page body: the same seeded call returns different
results on consecutive invocations.  Measured with ``work/perf/probe_paged_fp16_det.py``
(card 5, 20 identical calls, same inputs/reference):

  * shipped (5,7): llama-8b-rope-prefill float16 15/20 calls wrong (max err 0.062, tol 0.032),
    bfloat16 0.104-0.151 (tol 0.032), qwen3-ragged-odd bfloat16 0.085 (tol 0.016);
  * KL1=4, VL1=4: 20/20 identical, float16 0.000122, bfloat16 0.000977 PASS;
  * the safe set over a knob sweep is KL1 <= VL1 <= 4 (`(3,3)`, `(2,3)`, `(2,2)` pass;
    `(3,2)`, `(2,7)`, `(5,2)`, `(5,7)` and `CVGQA_V35=deep4` with 8 stages fail).
  * the paged-direct v35p image (5,7) is 20/20 PASS on llama-8b; the race is in the de-page
    body, so the paged-direct path is not touched here.

This module clamps the v35 module's two globals to that safe set and clears the builder's
cache so the clamped values are compiled.  It affects only code that builds through
``gqa_varlen_v35`` (the de-page fallback); the paged-direct image has its own module.

Gate: ``TILEOPS_GQAPAGED_V35_SAFE_PIPE=1`` (default 0); imported only when set.
A/B/A on card 4 (same window, 5 repeats, read-flush):
  5,7 -> 0.8915 / 0.8925 ms (MFU 39.35 / 39.31); 4,4 -> 0.8943 ms (MFU 39.23)
  => 26-case arithmetic mean 7.925 -> ~7.921%, i.e. the fix is numerically exact at no
  material performance cost (see work/perf/out/pagedv35safe-1221).
"""

from __future__ import annotations

from tileops.kernels.ascend.attention import gqa_varlen_v35 as _v35

# Safe set: k_l1 is consumed one stage before v_l1 (so its version count may not exceed
# v_l1's), and more than 4 versions on the 3-stage loop is a race.
_SAFE_MAX = 4
_kl1 = min(_v35._V35_KL1, _SAFE_MAX)
_vl1 = min(max(_v35._V35_VL1, _kl1), _SAFE_MAX)
_v35._V35_KL1 = _kl1
_v35._V35_VL1 = _vl1
# The builder is lru_cached on its arguments only; drop any build made with the old counts
# (the TIR itself carries the version annotation, so this also avoids stale tilelang hits).
_v35._compile_gqa_varlen_kernel.cache_clear()
