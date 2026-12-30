# GLAChunkBwdOp · OpenTileIR 开发复现

输入为 `q, k, v, g, h, do, dht`，返回四个 FP32 梯度 `dq, dk, dv, dg`。范围限定 B=2、H=4、D=64、chunk_size=64，序列长度 2048、4096、8192、16384 各测 BF16 和 FP16。只验证了这些形状和精度。

把门控指数和递推输入从逐头扫描中移出，改由每个块并行预计算。状态核并行执行正向状态与反向梯度递推，只计算用得到的块边界。梯度核按块融合四个输出。此版只读取 `h[:,0]` 后重建状态，复测仍传入完整前向状态。

## 环境与接口

按仓库 OpenTileIR 环境说明配置 Ascend950PR_9579。版本、用例及实现指纹见 [environment.json](../environment.json)。本轮基于 OpenTileAS `0c6414e7`、OpenTileIR `f445126e`、OpenTileConverter `940c611c`，未另加旧版编译器说明中的三个补丁。使用新编译缓存，不混用旧同名内核。将本目录加入 `PYTHONPATH`，通过 `opentile_runner.factory("GLAChunkBwdOp", case)` 取得实现。

## 开发复测步骤

1. 使用 TileOPs `ascend950` 的 `2362d1e9d7f48407867bd2463b0bbfee3ab2c023`，从团队仓执行 `python -B scripts/validation/acceptance.py GLAChunkBwdOp --audit`。使用原始 manifest 和 workload 实例化 8 个 case，按团队规则取种子。
2. 对应版本的 GPU 前向无法在该 950PR 环境直接调用。开发复测在计时外用同版 Torch 前向生成 FP32 分块状态，保留原生反向参考及校验器。**只将初始状态和末端梯度置零，禁止将整段 h 清零。** 按[环境指南](../../../../docs/guides/opentile.md)准备好已授权的空闲卡，确认只对进程暴露该卡。把 TileOPs 根目录、其 `src`、本候选目录及 `operators/FP8QuantPerTokenGroupFwdOp/submission/candidate` 加入 `PYTHONPATH`，从仓库根目录运行下列复现代码。

```python
from dataclasses import replace
from hashlib import sha256

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import mean

import torch
import torch_npu
import tilelang
import triton
from tileops.manifest import load_adts, load_manifest, load_workloads
from tileops.manifest.plan import entry_plan
from tileops.manifest.workload import instantiate
from workloads.device import set_run_device
from timer import DevTimer
from benchmarks._cases.linear_attention import ENTRIES
from benchmarks.api import Case
from benchmarks.ascend.runner import benchmark_case
from workloads.linear_attention.gla import gla_fwd_chunked_torch
from opentile_runner import factory


def inputs(w):
    q, k, v, g, _, do, dht = w.gen_inputs()
    a = w.arguments()
    _, h = gla_fwd_chunked_torch(q, k, v, g, a["chunk_size"], scale=a["scale"],
                                 initial_state=None, with_chunk_states=True)
    return q, k, v, g, h, do, torch.zeros_like(dht)


class Timer(DevTimer):
    def measure(self, fn, inputs, *, reset, name):
        kernels = []

        def trace(frame, event, value):
            if event == "return" and frame.f_code.co_name == "run" and value is not None:
                if frame.f_globals.get("__name__") == "triton.runtime.jit":
                    kernels.append(value)

        data = self.sample(fn, inputs, reset=reset, name=name, trace=trace)
        assert kernels and all(k.metadata.target == target and k.asm["npubin"] for k in kernels)
        return data


set_run_device("npu")
assert torch.npu.device_count() == 1
torch.npu.set_device(0)
target = triton.runtime.driver.active.get_current_target()
assert target.backend == "opentile_ascend" and target.arch == "Ascend950PR_9579"
op = "GLAChunkBwdOp"
spec = json.loads(Path("scripts/stages/cases.json").read_bytes())[op]
plan = entry_plan(op, load_manifest()[op], load_adts(), resolve=False)
calls = {c.case_id: c for w in load_workloads(op) for dt in w.get("dtype_cases") or [{}]
         for c in [instantiate(plan, w, dt)]}
assert spec.keys() == calls.keys() and len(spec) == 8
scores = []
with TemporaryDirectory() as tmp:
    timer = Timer(Path(tmp), 15)
    for cid, contract in spec.items():
        torch.manual_seed(int.from_bytes(sha256(f"{op}::{cid}".encode()).digest()[:4], "little"))
        case = Case(cid, calls[cid], replace(ENTRIES[op], inputs=inputs))
        assert json.loads(json.dumps(case.params)) == contract["params"]
        r = benchmark_case(case, factory(op, case), timer, name=cid)["opentile"]
        assert r["correctness"]["checked_outputs"] == r["correctness"]["total_outputs"] == 4
        ms = r["measurement"]["latency_ms"]
        scores.append(contract["declared_bytes"] * 1e5 / 1.6e12 / ms)
        print(cid, r["correctness"], r["measurement"]["samples_ms"], scores[-1])
        case._release()
print("mean MBU (%)", mean(scores))
```

3. 每例用 `GLAChunkwiseCall.verification()` 检查全部四个梯度，再计时。计时器基于团队仓 `9415168b` 下 `operators/FP8QuantPerTokenGroupFwdOp/submission/candidate/timer.py` 的 `DevTimer.sample`。用最后一次预热识别实际派发路径。预热 3 次、每次采样前刷洗 1 GiB、15 次设备忙碌区间并集取均值。编译、生成状态及参考反向均在计时外。逐例以声明字节数除以耗时和 1.6 TB/s，8 例等权平均。
4. [results.jsonl](../results.jsonl) 只保留预定正序全量结果。逆序复测与 2K 两种输入类型的非零初始状态及非零末端梯度诊断见 [经验](../experience.md)，不混入 8 例。未锁频，缺正式 GPU 同输入、完整 pytest、三轮 compare_three 和独占证据。本次只提交 S3。
