"""Small development test, independent of operator results and benchmark timing."""

import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def add_kernel(x, y, out, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    tl.store(out + i, tl.load(x + i) + tl.load(y + i))


def run(device):
    torch.npu.set_device(device)
    name = torch.npu.get_device_name()
    if name != "Ascend950PR_9579":
        raise RuntimeError(f"实际设备 {name} 与目标 950PR_9579 不符，停止测试")
    x = torch.arange(4096, dtype=torch.float32)
    y = x.flip(0) * 0.25
    a, b = x.npu(), y.npu()
    out = torch.full_like(a, float("nan"))
    kernel = add_kernel[(4,)](a, b, out, block=1024)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), x + y, rtol=0, atol=0)
    for key in ("ttir", "opentile", "opentileir"):
        if not kernel.asm.get(key):
            raise RuntimeError(f"缺少编译产物 {key}")
    if not kernel.asm.get("npubin", b"").startswith(b"\x7fELF"):
        raise RuntimeError("未生成有效的 NPU ELF 文件")
    print("OT_NPU_ADD_PASS", name, torch.npu.current_device(), sorted(kernel.asm))
