"""Additional untimed precision tests. Run only after the project's own suite."""
from hashlib import sha256
import torch
import json
from amax import AmaxFwdOp
from pathlib import Path

with open("stress.jsonl", "x") as log:
    for case in json.loads(Path("cases.json").read_bytes()):
        shape, kind = case["params"]["x"]
        dtype = getattr(torch, kind)
        rows, width = shape[-2:]
        op = AmaxFwdOp(case["params"]["dim"])
        x = torch.full(shape, -1., dtype=dtype)
        z = x.reshape(-1, rows, width)
        # Competing infinities and NaNs in every quadrant and all lanes.
        z[:, 0, :] = -torch.inf
        z[:, 1, :] = torch.finfo(dtype).min
        z[:, 2, :] = -0.
        z[0, 2, 0] = 0.
        lanes = 256 // x.element_size()
        for i in range(3, rows):
            plane = (i//4) % len(z)
            j = ((i//16) % 4 * (width//4) + (i%4)*lanes+(i*11)%lanes) % width
            if i < 35:
                z[0,i,(j+2)%width] = torch.inf
                z[plane,i,j] = float("nan") if i%2 else -float("nan")
            else:
                z[plane,i,j] = 1.+(i%100)
        ref = x.float().amax(dim=op.dim).to(dtype)
        y = op(x.npu()).cpu()
        torch.testing.assert_close(y,ref,atol=0,rtol=0,equal_nan=True)
        data = (Path("precision")/case["case_id"]/"amax.npubin").read_bytes()
        assert data == op.compiled.asm["npubin"]
        print(json.dumps(dict(case=case["case_id"], n=rows, nan=int(y.isnan().sum()),
                              npubin=sha256(data).hexdigest())), file=log,flush=True)
print("STRESS_PASS", flush=True)
