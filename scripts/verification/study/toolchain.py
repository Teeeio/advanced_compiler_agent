"""Collect the installed DSL surface without importing untrusted operator files."""
import ast
import csv
import importlib
import json
from pathlib import Path

LANG = "tilelang.ascend.language"
PORT = "tilelang.language"
MODULES = (LANG, PORT, "tilelang", "tilelang.carver.arch.driver", "tilelang.layout", "torch_npu")


def probe():
    result = {}
    for name in MODULES:
        try:
            mod = importlib.import_module(name)
        except (ImportError, OSError, RuntimeError) as exc:
            result[name] = {"error": type(exc).__name__}
        else:
            result[name] = {"symbols": sorted(x for x in dir(mod) if not x.startswith("_"))}
    print("SDK", {k: v.get("error", len(v.get("symbols", []))) for k, v in result.items()}, flush=True)
    return result


def imports(path):
    tree = ast.parse(path.read_text("utf-8-sig"))
    aliases = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name in MODULES:
                    aliases[a.asname or a.name] = a.name
                    yield a.name, "", n.lineno
        if isinstance(n, ast.ImportFrom) and n.module in MODULES:
            for a in n.names:
                yield n.module, a.name, n.lineno
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            key = ast.unparse(n.func.value)
            if key in aliases:
                yield aliases[key], n.func.attr, n.lineno


def render(raw, output):
    root = Path(__file__).resolve().parents[3]
    sdk, = (r["study"]["sdk"] for r in raw["results"] if "sdk" in r.get("study", {}))
    if raw["device"] != "Ascend910B2C" or set(sdk) != set(MODULES):
        raise ValueError("wrong platform or incomplete SDK probe")
    rows = []
    for manifest in sorted((root / "operators").glob("*/MANIFEST.yaml")):
        refs = {}
        for path in sorted((manifest.parent / "kernel").rglob("*.py")):
            for name, sym, line in imports(path):
                refs.setdefault((name, sym), f"{path.relative_to(root).as_posix()}#L{line}")
        absent, gaps = set(), set()
        sources = []
        for (name, sym), pos in refs.items():
            if "error" in sdk[name]:
                if name not in absent:
                    sources.append(pos)
                absent.add(name)
            elif sym and sym != "*" and sym not in sdk[name]["symbols"]:
                gaps.add(name + "." + sym)
                sources.append(pos)
        # Only a migration hint. Never replace an import or claim a successful compilation.
        port = sorted({s for n, s in refs if n == LANG and s and s != "*"
                       and s not in sdk[PORT].get("symbols", [])})
        rows.append([manifest.parent.name, len(refs), " ".join(sorted(absent)), " ".join(sorted(gaps)),
                     " ".join(port), " ".join(dict.fromkeys(sources))])
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["op", "unique_refs", "import_errors", "unlisted_symbols",
                         "unlisted_after_language_change", "sources"])
        writer.writerows(rows)
    print("packages", len(rows), "import errors", sum(bool(r[2]) for r in rows),
          "additional DSL differences", sum(bool(r[4]) for r in rows))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("receipt", type=Path)
    ap.add_argument("csv", type=Path)
    args = ap.parse_args()
    render(json.loads(args.receipt.read_text("utf-8")), args.csv)
