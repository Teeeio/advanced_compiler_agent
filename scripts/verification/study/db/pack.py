"""Build the reviewed, standalone three-arm trial; the archive contains no ledger."""
import json
from pathlib import Path
import sys
if __package__:
    from ..ac import pack as ac
    from ..bc import pack as bc
    from . import vector, hybrid
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from study.ac import pack as ac
    from study.bc import pack as bc
    from study.db import vector, hybrid

HERE = Path(__file__).resolve().parent
RESERVE = dict(add="editC", rms="edit", amax="editC", minp="edit", topp="w768", ssd="inplace")


def build():
    kb = json.loads((bc.STUDY / "agent-bc/facts.json").read_bytes())
    files, plan = ac.build()
    other, bplan = bc.build(kb)
    files.update(other)
    files["core"] = (ac.HERE / "run.py").read_text(encoding="utf8")
    files["feedback"] = (HERE / "feedback.py").read_text(encoding="utf8")
    for op, spec in plan.items():
        b = bplan[op]
        spec["noms"] = {"A": spec["noms"]["A"], "B": b["noms"]["B"]}
        spec["choices"].update(b["choices"])
        family = vector if op in vector.MENU else hybrid
        spec.update(start="editC" if op == "ssd" else "kbB", reserve=RESERVE[op],
                    options=list(family.MENU[op]))
        assert {spec["start"], spec["reserve"]} <= set(spec["noms"]["B"])
        for key in spec["options"]:
            name = "db_" + op + "_" + key
            code = family.transform(op, key, files[spec["module"]])
            compile(code, name+".py", "exec")
            assert all(code != files[other] for other in spec["choices"].values())
            files[name] = code
            spec["choices"][key] = name
    return files, plan


if __name__ == "__main__":
    ac.archive(sys.argv[1], *build(), entry=HERE / "launch.py")
