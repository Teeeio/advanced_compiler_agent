# SSDChunkScanFwdOp · OpenTileIR

本轮只验证 `ssd-scan-fused-1222` 的四个连续布局输入。环境为 Ascend950PR_9579、驱动 25.7.rc1.10、CANN 各组件 9.2.0、Python 3.12.9、Torch 2.13.0+cpu、torch-npu 2.13.0.rc1、TileLang 0.1.15、Triton 3.6.0，目标 opentile_ascend。测试未锁频。

在仓库根目录核对当前清单，按 [OpenTile 指南](../../../../docs/guides/opentile.md) 加载环境。

```bash
python -B scripts/stages/check.py SSDChunkScanFwdOp --describe
bash scripts/setup/opentile/ot.sh check
```

进入本目录，将下面的调用入口交给 TileOPs 的 SSDChunkScanFwdOp 默认 binder。按清单种子构造各例输入。分块固定为 256，要求连续存储、单组、每头宽度 64、状态宽度 128，输出为 FP32。

```python
import torch
import torch_npu
from row import _scan_row

class Scan:
    def __call__(self,x,cb,dA_cumsum,C,prev_states,dt):
        b,c,g,q,_=cb.shape
        h,p=x.shape[-2:]
        n=C.shape[-1]
        assert (q,p,n,g)==(256,64,128,1)
        y=torch.empty_like(x,dtype=torch.float32)
        args=(x,cb,dA_cumsum,dt,C,prev_states,y,h,g,c,q,p,n)
        self.kernel=_scan_row[(b*c*h,)](*args,enable_fp_fusion=False)
        return y

scan = Scan()
```

实测时在多版本文件 `opentile_scan.py` 中加载的独立内核段与本目录 `row.py` 逐字节一致。上面摘录了 `trial.py` 中实际选中的 row 调用，省去其他版本分支。`environment.json` 中 source_sha256、trial_sha256、artifact_sha256 分别对应原多版本文件、原测试入口及该内核段，均从回收源码核对。每例另存四级编译产物摘要及三轮 NPU 比较记录。

按清单做三轮 NPU 原生比较，最后一轮通过后预热 3 次、采样 15 次，采样前刷新 1 GiB。每次取设备任务时间并集，AIC 与 AIV 同名重叠区间只计一次，排除编译与主机等待。取每例中位数，按 378.4704 TFLOP/s 和 1.6 TB/s 换算双指标并等权平均。尚缺同输入 GPU 对照和正式验收证据。
