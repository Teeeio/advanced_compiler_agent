"""Register the R11 snapshot as a separate implementation for the Ascend runner."""

from benchmarks.api import Implementation

from .SharedExpertMLPFwdOp import SharedExpertMLPKernel


def implementations(op_name, case):
    if op_name != "SharedExpertMLPFwdOp":
        return {}
    hidden, _, down = case.inputs
    tokens, width = hidden.shape
    kernel = SharedExpertMLPKernel(
        tokens, width, down.shape[1], hidden.dtype, device_index=hidden.device.index
    )
    return {"shared-r11": Implementation(kernel)}
