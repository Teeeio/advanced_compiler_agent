"""Pair the frozen C proposals with one evidence-guided substitution at most per op."""
import hashlib
import json
from pathlib import Path
import sys

if __package__:
    from ..ac import pack
    from . import proposals
    from .retrieve import STUDY
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ac import pack
    from bc import proposals
    from bc.retrieve import STUDY


def build(snapshot):
    files, plan = pack.build()
    original = json.loads((STUDY / "agent-ac/inputs.json").read_bytes())
    for op, spec in plan.items():
        source = files[spec["module"]]
        c = spec["noms"]["C"]
        assert c == original[op]["noms"]["C"]
        assert hashlib.sha256(source.encode()).hexdigest() == original[op]["source_sha256"]
        b = c.copy()
        change, references, _ = proposals.DECISIONS[op]
        facts = snapshot["matches"][op]
        assert references and set(references) <= {f["pr"] for f in facts}
        if change:
            idx = c.index(change)
            code = proposals.transform(op, source)
            tag = "bc_" + op
            compile(code, tag + ".py", "exec")
            assert all(code != files[spec["choices"][key]] for key in ("base", *c))
            files[tag] = code
            spec["choices"]["kbB"] = tag
            b[idx] = "kbB"
            spec["slot"] = idx
        spec["noms"] = {"B": b, "C": c}
        spec["choices"] = {k: v for k, v in spec["choices"].items() if k in ("base", *c, *b)}
    used = {name for spec in plan.values() for name in spec["choices"].values()}
    files = {k: v for k, v in files.items() if not k.startswith("ac_") or k in used}
    return files, plan


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_bytes())
    pack.archive(sys.argv[2], *build(data))
