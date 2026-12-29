"""Host checks by default. Only ot.sh smoke DEVICE may launch the test kernel."""

import os
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory


def check_host():
    home = os.getenv("OT_HOME")
    cxx = os.getenv("CXX") or os.getenv("CC") or ("clang++" if shutil.which("clang++") else "g++")
    for name in ("ccec", cxx, "opentileas", "tile-opt", "tile-translate"):
        tool = shutil.which(name)
        if not tool:
            sys.exit(f"找不到 {name}，请检查 CANN、编译器和 OpenTileAS 的 PATH。")
        print(name, tool)
        if name in ("opentileas", "tile-opt", "tile-translate"):
            if home and Path(tool).parent not in (Path(home) / "OpenTileAS/build/bin", Path(home) / "build/as/bin"):
                sys.exit(f"{name} 来自其他环境，请检查 OT_HOME。")
            subprocess.run([tool, "--help"], stdout=subprocess.DEVNULL, check=True)

    for package in ("torch", "torch-npu"):
        print(package, version(package))
    import triton
    from triton._C import libtriton

    root = Path(triton.__file__).resolve().parent
    print("Python", sys.executable, sys.version.split()[0], "Triton", root)
    if home and root not in ((Path(home) / "python/triton").resolve(), (Path(home) / "Converter/python/triton").resolve()):
        sys.exit("加载了其他 Triton，请检查 PYTHONPATH 和 OT_HOME。")
    if not hasattr(libtriton, "opentile"):
        sys.exit("当前 Triton 缺少 OpenTile 扩展，请使用 OpenTileConverter 构建的版本。")
    if not (root / "backends/opentile/targets/ascend/runtime_ext.cpp").is_file():
        sys.exit("缺少 Ascend 运行时源码 runtime_ext.cpp，请检查 Converter 安装包。")
    opt = Path(libtriton.__file__).with_name("open-tile-ir-opt")
    tool = str(opt) if opt.is_file() else shutil.which("open-tile-ir-opt")
    if not tool:
        sys.exit("未找到 Converter 的 open-tile-ir-opt，请检查构建产物。")
    print("open-tile-ir-opt", tool)
    subprocess.run([tool, "--help"], stdout=subprocess.DEVNULL, check=True)
    target = triton.runtime.driver.active.get_current_target()
    if (target.backend, target.arch) != ("opentile_ascend", "Ascend950PR_9579"):
        sys.exit(f"编译目标不匹配 {target}")
    print("OT_HOST_CHECK_PASS", target, "仅确认编译目标，未验证设备")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        check_host()
    else:
        for flag in ("OT_DUMP_ONLY", "TRITON_INTERPRET", "TRITON_COMPILE_ONLY",
                     "OPENTILE_COMPILE_ONLY", "TRITON_KERNEL_OVERRIDE"):
            if os.getenv(flag):
                sys.exit(f"上卡前请 unset {flag}，避免走调试或替代路径。")
        with TemporaryDirectory(prefix="ot-smoke-") as cache:
            os.environ.update(TRITON_CACHE_DIR=cache, TRITON_ALWAYS_COMPILE="1",
                              TRITON_STORE_BINARY_ONLY="0")
            check_host()
            from smoke import run

            run(int(sys.argv[1]))
