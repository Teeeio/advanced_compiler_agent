"""Compile-only verification that l2_hints.py only changes L2 cache modes.

Checks, for each path (row_panel, persistent, half_panel):
  1. generated source of base vs candidate is identical after normalizing every
     ``asc_load_l2_cache_mode(<n>)`` to ``(*)``;
  2. every GM->L1 copy sourced from C_mat / B_mat in the candidate carries the
     expected mode (row_panel/persistent: C=4, B=4; half_panel: C=4, B=3);
  3. all other GM->L1 copies keep mode 0 and counts are reported.
Also dumps both .cce files under profiles/codegen_l2/.
"""
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FACTORIES = (
    ("row_panel", "_ssd_chunk_coupling_kernel_row_panel",
     (1, 16, 1, 256, 128, "float16")),
    ("persistent", "_ssd_chunk_coupling_kernel_persistent",
     (3, 12, 8, 256, 128, "float16")),
    ("half_panel", "_ssd_chunk_coupling_kernel_half_panel",
     (4, 8, 1, 256, 128, "bfloat16")),
)
EXPECT_MODES = {
    "row_panel": {"C_mat": 4, "B_mat": 4},
    "persistent": {"C_mat": 4, "B_mat": 4},
    "half_panel": {"C_mat": 4, "B_mat": 3},
}


def load(path, tag):
    spec = importlib.util.spec_from_file_location(f"l2_{tag}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"l2_{tag}"] = mod
    spec.loader.exec_module(mod)
    return mod


def compile_src(mod, fn_name, geom):
    ker = getattr(mod, fn_name)(*geom)
    return ker.get_kernel_source()


def main():
    outdir = HERE / "profiles" / "codegen_l2"
    outdir.mkdir(parents=True, exist_ok=True)
    base = load(str(HERE / "deployed_baseline.py"), "base")
    cand = load(str(HERE / "l2_hints.py"), "cand")
    report = {}
    ok = True
    for name, fn_name, geom in FACTORIES:
        sb = compile_src(base, fn_name, geom)
        sc = compile_src(cand, fn_name, geom)
        (outdir / f"base__{name}.cce").write_text(sb, encoding="utf-8")
        (outdir / f"cand__{name}.cce").write_text(sc, encoding="utf-8")
        norm = lambda s: re.sub(r"asc_load_l2_cache_mode>\(\d+\)", "asc_load_l2_cache_mode>(*)", s)
        only_modes = norm(sb) == norm(sc)
        diffs = []
        if not only_modes:
            # show first differing lines for diagnosis
            bl, cl = sb.splitlines(), sc.splitlines()
            for i, (a, b) in enumerate(zip(bl, cl), 1):
                if a != b and norm(a) != norm(b):
                    diffs.append((i, a[:160], b[:160]))
                    if len(diffs) >= 5:
                        break
        # audit GM->L1 copies in candidate
        modes = {}
        offenders = []
        for line in sc.splitlines():
            if "asc_copy_gm2l1_" not in line:
                continue
            m_mode = re.search(r"asc_load_l2_cache_mode>\((\d+)\)", line)
            mode = int(m_mode.group(1)) if m_mode else None
            tensor = "C_mat" if "&(C_mat[" in line else "B_mat" if "&(B_mat[" in line else "other"
            modes.setdefault((tensor, mode), 0)
            modes[(tensor, mode)] += 1
            want = EXPECT_MODES[name].get(tensor, 0)
            if mode != want:
                offenders.append({"line": line.strip()[:200], "tensor": tensor, "mode": mode, "want": want})
        # also count base modes
        base_modes = {}
        for line in sb.splitlines():
            if "asc_copy_gm2l1_" not in line:
                continue
            m_mode = re.search(r"asc_load_l2_cache_mode>\((\d+)\)", line)
            mode = int(m_mode.group(1)) if m_mode else None
            tensor = "C_mat" if "&(C_mat[" in line else "B_mat" if "&(B_mat[" in line else "other"
            base_modes[(tensor, mode)] = base_modes.get((tensor, mode), 0) + 1
        path_ok = only_modes and not offenders
        ok = ok and path_ok
        report[name] = {
            "sha_base": hashlib.sha256(sb.encode()).hexdigest(),
            "sha_cand": hashlib.sha256(sc.encode()).hexdigest(),
            "only_cache_mode_changes": only_modes,
            "non_mode_diffs": diffs,
            "base_gm2l1_modes": {f"{k[0]}|{k[1]}": v for k, v in base_modes.items()},
            "cand_gm2l1_modes": {f"{k[0]}|{k[1]}": v for k, v in modes.items()},
            "offenders": offenders,
            "pass": path_ok,
        }
        print(f"[{name}] pass={path_ok} only_modes={only_modes} sha {report[name]['sha_base'][:12]} -> {report[name]['sha_cand'][:12]}")
        print("   base modes:", report[name]["base_gm2l1_modes"])
        print("   cand modes:", report[name]["cand_gm2l1_modes"])
        if offenders:
            print("   OFFENDERS:", offenders[:3])
    (outdir / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("OVERALL", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
