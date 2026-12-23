"""Build the isolated A/C trial. Only reviewed kernel sources go to the device."""
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

if __package__:
    from . import open_x, open_y
else:
    import open_x
    import open_y

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
# module, anchor case, common TileLang entry point, two unseen sizes, identical parameter nominations
OPS = {
    "add": ("add", "hidden-state-prefill-fp32", "tl_ub4096", [1024, 3072], ["flat8192", "flat2048"]),
    "rms": ("rms_native", "llama-8b-prefill-bfloat16", "tl_rms_256", [1024, 3072], ["w1024", "w512"]),
    "amax": ("amax_tile", "hidden-state-bfloat16", "tl_amax_128", [1024, 3072], ["w512", "w256"]),
    "minp": ("minp_tile", "llama-8b-b64-bfloat16", "tl_max_masked_fill", [32, 128], ["split8", "split4"]),
    "topp": ("topp_tile", "llama-8b-b1-fp32", "tl_lane_gather", [4, 16], ["w768", "w384"]),
    "ssd": ("chunk_state_tile", "mamba2-780m-float16-float32", "tl_decay_bmm", [2048, 3072], ["inplace", "weight_contig"]),
}


def parameter(op, name, src):
    if op == "add":
        # Flatten both complete tensors without padding. All sizes divide 2 * width.
        width = int(name[4:])
        code = (STUDY / "add_guided.py").read_text(encoding="utf8")
        kernel = code[code.index("    global tl, T"):].replace("8192", str(width))
        return src[:src.index("def build(")] + "def build(case, variant):\n" + kernel + "\n" + src[src.index("def check("):]
    if op == "rms":
        return src.replace('width = int(variant.rsplit("_", 1)[1])', "width = " + name[1:])
    if op == "amax":
        return src.replace("width = WIDTHS[variant]", "width = " + name[1:])
    if op == "minp":
        return src.replace("1 if rows % 32 == 0 else 32", name[5:])
    if op == "topp":
        width = int(name[1:])
        return (src.replace("1, 128)", f"1, {width})").replace("// 128", f"// {width}")
                .replace("k * 128", f"k * {width}").replace("T.serial(8)", f"T.serial({width//16})")
                .replace("k * 8 + j", f"k * {width//16} + j"))
    expr = "x.view(b, c, q, h, p).float() * weight.permute(0, 2, 3, 1).unsqueeze(-1)"
    if name == "inplace":
        return src.replace(expr, "x.view(b, c, q, h, p).float().mul_(weight.permute(0, 2, 3, 1).unsqueeze(-1))")
    return src.replace(expr, expr.replace(".unsqueeze", ".contiguous().unsqueeze"))


def build():
    sources = {m: (STUDY / (m+".py")).read_text(encoding="utf8")
               for m in ["experiment", "rms", "amax", "minp", "topp", "topp_stable"]}
    sources["runner"] = (STUDY.parent / "runner.py").read_text(encoding="utf8")
    plan = {}
    for op, (module, case, variant, hidden, names) in OPS.items():
        src = (STUDY / (module+".py")).read_text(encoding="utf8")
        sources[module] = src
        choices = {"base": module}
        for name in names:
            tag = "ac_" + op + "_" + name
            code = parameter(op, name, src)
            assert src != code
            sources[tag] = code
            choices[name] = tag
        first, second = [policy.transform(op, src) for policy in (open_x, open_y)]
        assert first != src and second != src
        if op == "minp":
            # Both policies use exactly 12 segments for all three frozen shapes.
            assert 128256 % 96 == 0 and all(n % 32 == 0 for n in [64, *hidden])
            assert second.replace(" and vocab % 96 == 0 else (1 if rows % 32 == 0 else 32)", " else 32") == first
            second = first
        noms = {}
        for side, code in (("A", first), ("C", second)):
            name = "edit" if first == second else "edit" + side
            tag = "ac_" + op + "_" + name
            choices[name] = tag
            sources[tag] = code
            noms[side] = names + [name]
        plan[op] = dict(module=module, case=case, variant=variant, hidden=hidden, noms=noms, choices=choices)
    for name, code in sources.items():
        compile(code, name+".py", "exec")
    return sources, plan


def archive(path, files, plan, entry=HERE / "run.py"):
    with ZipFile(path, "x", ZIP_DEFLATED) as z:
        z.write(entry, "__main__.py")
        z.writestr("plan.json", json.dumps(plan))
        for name, code in files.items():
            z.writestr("src/"+name+".py", code)
    print(hashlib.sha256(Path(path).read_bytes()).hexdigest())
    print({op:v["noms"] for op,v in plan.items()})


if __name__ == "__main__":
    archive(sys.argv[1], *build())
