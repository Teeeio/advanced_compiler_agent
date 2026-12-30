"""Linux CI exercises the entry points offline with disposable local fixtures."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("ot.sh").resolve()


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux toolchain entry points")
class SetupTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.home = self.root / "installed"
        self.env = dict(HOME=tmp.name, PATH=f"{tmp.name}:/usr/bin:/bin",
                        OT_HOME=str(self.home), OT_GIT_BASE=tmp.name,
                        OT_PYTHON=sys.executable, GIT_ALLOW_PROTOCOL="file",
                        GIT_CONFIG_NOSYSTEM="1", ASCEND_RT_VISIBLE_DEVICES="5")

    def cli(self, *args, fail=False):
        p = subprocess.run(["bash", SCRIPT, *args], cwd=self.root, env=self.env,
                           text=True, capture_output=True)
        self.assertEqual(p.returncode != 0, fail, p.stdout + p.stderr)
        return p.stdout + p.stderr

    def test_fail_before_setup_or_device_use(self):
        self.env["OT_DMA_1D"] = "yes"
        self.assertIn("只接受 0 或 1", self.cli("install", fail=True))
        self.env["OT_DMA_1D"] = "1"
        self.assertIn("仅用于 install", self.cli("check", fail=True))
        del self.env["OT_DMA_1D"]
        self.home.mkdir()
        self.assertIn("不会覆盖", self.cli("install", fail=True))
        self.assertIn("不完整", self.cli("check", fail=True))
        del self.env["OT_HOME"]
        for args in ([], ["-1"], ["0", "1"]):
            self.assertIn("逻辑卡号", self.cli("smoke", *args, fail=True))
        self.env["OT_DUMP_ONLY"] = "1"
        self.assertIn("unset OT_DUMP_ONLY", self.cli("smoke", "0", fail=True))
        self.assertIn("opentile_ascend 5", self.cli("run", "bash", "-c",
                      'echo "$OPENTILE_TARGET $ASCEND_RT_VISIBLE_DEVICES"'))

    def test_offline_install_rejects_missing_or_changed_archives_before_build(self):
        del self.env["OT_GIT_BASE"]
        self.env.update(OT_OFFLINE_DIR=str(self.root), PIP_NO_INDEX="1")
        for name in ("ccec", "c++", "rpmkeys", "rpm2archive"):
            (self.root / name).symlink_to("/bin/false")
        source, llvm, rpms = "ot-src.tar.xz", "llvm-f6ded0be-ubuntu-x64-ot.tar.xz", "rpms.tar"
        digest = hashlib.sha256(b"").hexdigest()
        (self.root / "SHA256SUMS").write_text(
            "".join(f"{digest}  {name}\n" for name in (source, llvm, rpms)))
        (self.root / source).touch()
        self.assertIn(f"{llvm}: FAILED", self.cli("install", fail=True))
        (self.root / llvm).touch()
        (self.root / rpms).write_bytes(b"corrupt")
        self.assertIn(f"{rpms}: FAILED", self.cli("install", fail=True))
        self.assertFalse(self.home.exists())

    def test_host_check_requires_opentile_without_importing_torch(self):
        tools = self.home / "OpenTileAS/build/bin"
        tools.mkdir(parents=True)
        for name in ("ccec", "g++", "opentileas", "tile-opt", "tile-translate"):
            (tools / name).symlink_to("/bin/true")
        py = self.home / "python"
        triton = py / "triton"
        (triton / "_C").mkdir(parents=True)
        (triton / "_C/open-tile-ir-opt").symlink_to("/bin/true")
        runtime = triton / "backends/opentile/targets/ascend"
        runtime.mkdir(parents=True)
        (runtime / "runtime_ext.cpp").touch()
        (py / "torch.py").write_text("raise RuntimeError('device import during host check')")
        for package in ("torch", "torch_npu"):
            (py / (package + "-1.dist-info")).mkdir()
            (py / (package + "-1.dist-info/METADATA")).write_text(f"Name: {package}\nVersion: 1\n")
        (triton / "__init__.py").write_text(
            "from types import SimpleNamespace as NS\n"
            "target = NS(backend='opentile_ascend', arch='Ascend950PR_9579')\n"
            "runtime = NS(driver=NS(active=NS(get_current_target=lambda: target)))\n")
        plugin = triton / "_C/libtriton.py"
        plugin.touch()
        self.assertIn("缺少 OpenTile 扩展", self.cli("check", fail=True))
        plugin.write_text("opentile = object()")
        self.assertIn("OT_HOST_CHECK_PASS", self.cli("check"))

        # After an offline build, only OT_HOME is needed in a new terminal.
        (self.home / "build/as").mkdir(parents=True)
        tools.rename(self.home / "build/as/bin")
        converter = self.home / "build/converter/bin"
        converter.mkdir(parents=True)
        (triton / "_C/open-tile-ir-opt").rename(converter / "open-tile-ir-opt")
        (self.home / "Converter").mkdir()
        py.rename(self.home / "Converter/python")
        output = self.cli("check")
        self.assertIn("build/converter/bin/open-tile-ir-opt", output)
        self.assertIn("Converter/python/triton", output)
        self.assertIn("OT_HOST_CHECK_PASS", output)

    def test_each_parent_keeps_its_ir_revision(self):
        def git(path, *args):
            return subprocess.check_output(
                ["git", "-c", "user.name=CI", "-c", "user.email=ci@example.org", *args],
                env=self.env, cwd=path, text=True).strip()

        ir = self.root / "OpenTileIR.git"
        source = Path("lib/Dialect/Npu/Transforms/NPUNormalize/PostConversion/Memory/MemoryAccess.cpp")
        lines = SCRIPT.with_name("contiguous-1d.patch").read_text().splitlines(keepends=True)
        original = "".join(line[1:] for line in lines[5:] if line.startswith((" ", "-")))
        git(self.root, "init", "-q", "-b", "main", ir)
        revisions = {}
        for repo, path in (("OpenTileAS", "third_party/OpenTileIR"),
                           ("OpenTileConverter", "third_party/opentile/OpenTileIR")):
            git(ir, "commit", "-q", "--allow-empty", "-m", repo)
            revisions[repo] = git(ir, "rev-parse", "HEAD")
            parent = self.root / (repo + ".git")
            git(self.root, "init", "-q", "-b", "main", parent)
            (parent / ".gitmodules").write_text(
                f'[submodule "{path}"]\n path = {path}\n url = /unavailable.git\n')
            git(parent, "add", ".gitmodules")
            if repo == "OpenTileAS":
                (parent / source).parent.mkdir(parents=True)
                (parent / source).write_text(original)
                git(parent, "add", source)
            git(parent, "update-index", "--add", "--cacheinfo", "160000", revisions[repo], path)
            git(parent, "commit", "-qm", repo)
        for name in ("ccec", "cmake", "make", "patch", "c++"):
            (self.root / name).symlink_to("/bin/true")
        # No build scripts in the fixtures. Stop at the first build command.
        self.assertIn("build-tools/build.sh", self.cli("install", fail=True))
        manifest = (self.home / "revisions.txt").read_text()
        for repo, rev in revisions.items():
            self.assertIn(rev, manifest)
            self.assertEqual(git(self.home / repo, "submodule", "status").split()[0], rev)
        self.assertEqual((self.home / "OpenTileAS" / source).read_text(), original)

        self.env.update(OT_HOME=str(self.root / "dma"), OT_DMA_1D="1")
        self.assertIn("build-tools/build.sh", self.cli("install", fail=True))
        patched = (self.root / "dma/OpenTileAS" / source).read_text()
        self.assertIn("return steps[0].is(1) || extent(0) != shape[0];", patched)
        self.assertEqual(patched.replace("steps[0].is(1) || ", ""), original)

        upstream = self.root / "OpenTileAS.git"
        (upstream / source).write_text(patched)
        git(upstream, "commit", "-qam", "already patched")
        self.env["OT_HOME"] = str(self.root / "repeat")
        self.assertIn("MemoryAccess.cpp", self.cli("install", fail=True))
