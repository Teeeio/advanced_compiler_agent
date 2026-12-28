"""Compatibility re-export of the candidate GLA chunk forward kernel.

The shared public snapshot ships a separate ``linear_attention/gla_chunk_fwd.py``
whose forward class does not record the per-chunk states needed by the backward
workload. The candidate's ``sequence_modeling/gla_chunk.py`` owns the matching
forward class; re-export it here without registering another implementation.
"""

from tileops.kernels.ascend.sequence_modeling.gla_chunk import AscendGLAChunkFwdKernel

__all__ = ["AscendGLAChunkFwdKernel"]
