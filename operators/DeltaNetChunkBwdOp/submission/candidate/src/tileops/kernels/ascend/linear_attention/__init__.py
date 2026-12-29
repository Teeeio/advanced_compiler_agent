"""Ascend linear-attention kernels."""

from tileops.kernels.ascend.linear_attention.deltanet_bwd import AscendDeltaNetChunkBwdKernel
from tileops.kernels.ascend.linear_attention.deltanet_forward import AscendDeltaNetChunkFwdKernel
from tileops.kernels.ascend.linear_attention.gdn_fwd import AscendGDNFwdKernel
from tileops.kernels.ascend.linear_attention.gla_chunk_fwd import AscendGLAChunkFwdKernel

__all__ = [
    "AscendDeltaNetChunkBwdKernel",
    "AscendDeltaNetChunkFwdKernel",
    "AscendGLAChunkFwdKernel",
    "AscendGDNFwdKernel",
]
