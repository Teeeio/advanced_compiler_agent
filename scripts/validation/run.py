"""串行执行历史入口。请在隔离副本核对脚本和卡位，见 docs/reproduce.md。"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[2]
STEPS = ("correctness", "precision", "perf")


def run_step(op, step, output):
    log = output / f"{step}.log"
    if step == "correctness":
        if not (op / "tests").is_dir():
            return "缺少 tests/"
        xml = output / "pytest.xml"
        cmd = [sys.executable, "-B", "-m", "pytest", str(op / "tests"), "-q",
               "-p", "no:cacheprovider", f"--junitxml={xml}"]
    else:
        script = op / step / "run.sh"
        if not script.is_file() or not os.access(script, os.X_OK):
            return f"缺少可执行的 {step}/run.sh"
        cmd = ["bash", str(script)]
        # 旧入口参数不同。只为已知接口指定新的输出位置。
        if step == "perf":
            if op.name == "MLADecodeWithKVCacheFwdOp":
                return "旧入口固定物理设备，需在独立环境核对后单独执行"
            if op.name == "GQADenseBwdOp":
                cmd.extend(["--output", str(output / step)])
            elif op.name == "KDAFwdOp":
                os.environ["KDA_RESULTS_ROOT"] = str(output / step)
            else:
                cmd.append(str(output / step))
        elif op.name in {"Conv2dFwdOp", "NSACompressedVarlenFwdOp"}:
            cmd.append(str(output / "precision.json"))
        elif op.name == "MinPMaskFwdOp":
            cmd.extend(["--output", str(output / "precision.json")])
        elif op.name == "SSDChunkStateFwdOp":
            cmd.append(str(output / step))

    with log.open("wb") as stream:
        result = subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        return f"入口退出码 {result.returncode}，见 {log}"
    if step == "correctness":
        tests = ElementTree.parse(xml).findall(".//testcase") if xml.is_file() else []
        if not tests or any(e.tag in {"skipped", "failure", "error"} for t in tests for e in t):
            return "无有效用例、测试失败或存在跳过，见 pytest.xml"
    else:
        text = log.read_text("utf-8", errors="replace")
        if not text.strip() or re.search(
            r"(?im)^\s*\[?(?:skip(?:ped)?|fail(?:ed)?)\b|"
            r"\b(?:not[ _]requested|not[ _]run|no tests ran|[1-9]\d* (?:skipped|failed)|0 (?:tests?|cases?))\b|"
            r'"status"\s*:\s*"(?:skipped|failed|unmeasured)"', text
        ):
            return f"日志为空或包含未执行、失败或跳过标记，见 {log}"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("all", *STEPS))
    parser.add_argument("op", nargs="?")
    args = parser.parse_args()
    ops = [p for p in sorted((ROOT / "operators").iterdir())
           if p.is_dir() and not p.name.startswith(".") and args.op in (None, p.name)]
    if not ops:
        parser.error("未找到匹配的算子目录")
    device = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    if not device.isdecimal():
        parser.error("请用 ASCEND_RT_VISIBLE_DEVICES 指定已分配的单卡")
    # 这些旧入口各有卡号默认值。统一沿用本次分配，避免回落到其他卡。
    for key in ("TILEOPS_PHYSICAL_DEVICE", "CONV2D_DEVICE", "FP8_DEVICE", "MOE_FP8_DEVICE", "NSA_PERF_DEVICE", "CARD"):
        os.environ[key] = device
    if args.step == "all":
        if subprocess.call(["bash", str(Path(__file__).with_name("check_env.sh"))]):
            return 1

    local = ROOT / "reports/local"
    local.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=local))
    print(f"日志 {run}。旧入口可能回写算子目录，请仅使用隔离副本。", flush=True)
    failures = 0
    for op in ops:
        output = run / op.name
        output.mkdir()
        for step in STEPS if args.step == "all" else (args.step,):
            error = run_step(op, step, output)
            if error:
                failures += 1
                (output / "incomplete.txt").write_text(f"{step} {error}\n", encoding="utf-8")
                print(f"[未完成] {op.name}/{step} {error}", flush=True)
                break
            print(f"[已执行] {op.name}/{step}，请复核原始结果。", flush=True)
    print(f"共 {len(ops)} 个算子，未完成 {failures} 个。脚本不判定验收结论。")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
