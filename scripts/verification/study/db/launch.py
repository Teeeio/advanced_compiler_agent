"""Profile in a separate process, then freeze the D candidates before measuring any arm."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

blob, out = map(Path, sys.argv[:2])
package = hashlib.sha256(blob.read_bytes()).hexdigest()
log = out.with_name(out.stem + "-" + package[:12] + "-feedback.json")
with zipfile.ZipFile(blob) as z, tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    for item in z.namelist():
        if item.startswith("src/") and item.endswith(".py") or item == "plan.json":
            (folder / Path(item).name).write_bytes(z.read(item))
    plan = json.loads(z.read("plan.json"))
    subprocess.run([sys.executable, "-u", str(folder / "feedback.py"),
                    str(folder / "plan.json"), str(log)], check=True)
    history = json.loads(log.read_bytes())
    for op, spec in plan.items():
        spec["noms"]["D"] = [step["key"] for step in history[op]]
        assert len(set(spec["noms"]["D"])) == 3
        used = {"base"}.union(*spec["noms"].values())
        spec["choices"] = {k: v for k, v in spec["choices"].items() if k in used}
        print("LOCKED", op, spec["noms"]["D"], flush=True)
    sys.path.insert(0, tmp)
    import core
    core.run(plan, out, package, history)
