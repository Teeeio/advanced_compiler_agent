"""Export published facts for the six anchor cases only, before selecting any holdout."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
STUDY = ROOT / "reports/verification/910b2c-study"
SEARCH = ROOT / "tilelang-mlir-ascend-950/.agents/tools/kb_search.py"


def retrieve(snapshot):
    anchors = json.loads((STUDY / "agent-ac/inputs.json").read_bytes())
    matches = {}
    for op, entry in anchors.items():
        case = entry["shared"]
        result = subprocess.check_output([
            sys.executable, "-B", "-X", "utf8", str(SEARCH), "--verified-file", str(snapshot),
            "--device", "Ascend910B2C", "--operator", case["op"], "--case", case["case"],
        ])
        matches[op] = json.loads(result)["results"]
    return dict(snapshot_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(), matches=matches)


if __name__ == "__main__":
    data = retrieve(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("x", encoding="utf8", newline="\n") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
        file.write("\n")
