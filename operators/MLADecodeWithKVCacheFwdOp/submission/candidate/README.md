# MLADecodeWithKVCacheFwdOp

入口为 `mla_decode.py` 中的 `MLADecodeWithKVCacheFwdOp`。依赖 Triton 3.6.0 的 OpenTile 后端、OpenTileAS、CANN 9.2.0、Python 3.11.15、torch 2.10.0+cpu 和 torch_npu 2.10.0.post7。候选为单文件，两个源码指纹均取实际加载的该文件的 SHA-256。

按照 [opentile-seven 的构建及参考测试说明](https://github.com/theBei/opentile-seven/blob/a727dc1f5442c85b4f8971f32b74a1ae204b33cf/README.md) 准备 OT7 运行目录并加载 CANN，使用同版本的 verify.py 和 workloads。从团队仓库根目录执行以下命令，使用已授权空闲设备。团队环境的工具链检查见 [OpenTile 指南](../../../../docs/guides/opentile.md)。

```bash
export SUBMISSION="$PWD/operators/MLADecodeWithKVCacheFwdOp/submission"
cd "$OT7/src"
bash run.sh - <<'PY'
import hashlib, importlib, json, os, sys
from pathlib import Path
import verify, ops
d = Path(os.environ['SUBMISSION'])
sys.path.insert(0, str(d / 'candidate'))
mod = importlib.import_module('mla_decode')
assert hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest() == json.loads((d/'environment.json').read_bytes())['artifact_sha256']
ops.MLADecodeWithKVCacheFwdOp = mod.MLADecodeWithKVCacheFwdOp
for line in (d/'results.jsonl').read_text().splitlines():
    r = json.loads(line)
    label, dt = r['case_id'].rsplit('-', 1)
    case = next(w for key,w in verify.cases('mla', 'manifest') if key == label + str({'T': dt}))
    print(r['case_id'], verify.check('mla', case, r['seed']))
PY
```

验证范围为 ds-v3-serving-batch-bfloat16, ds-v3-single-request-bfloat16。逐项对照工作负载参考输出并检查输入未被修改。本命令仅验证正确性，调优阶段的对照条件与原始样本见 [优化经验](../experience.md)。其余用例与正式验收待完成。
