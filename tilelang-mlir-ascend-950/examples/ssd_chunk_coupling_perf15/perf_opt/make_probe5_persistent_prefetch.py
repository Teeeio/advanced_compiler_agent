"""Generate probe5: grouped persistent cross-task L1 double-slot prefetch (compile-only first).

Only ``_ssd_chunk_coupling_kernel_persistent`` is touched:
  * the 4 L1 input buffers cl1a/cl1b/bl1a/bl1b get 2 versions each
    (8 x 32 KB = 256 KB L1, still <= 512 KB);
  * ``for w in T.serial(nlocal)`` becomes ``T.Pipelined(nlocal, num_stages=2)``
    so the scheduler can issue task w+1's loads while task w computes.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "deployed_baseline.py"
OUT = HERE / "probe5_persistent_prefetch.py"

LOOP_OLD = "            for w in T.serial(nlocal):\n"
LOOP_NEW = (
    "            T.annotate_buffer_versions({cl1a: 2, cl1b: 2, bl1a: 2, bl1b: 2})\n"
    "            for w in T.Pipelined(nlocal, num_stages=2):\n"
)


def main():
    src = BASE.read_text(encoding="utf-8")
    if src.count(LOOP_OLD) != 1:
        raise SystemExit(f"persistent loop marker count = {src.count(LOOP_OLD)}")
    src = src.replace(LOOP_OLD, LOOP_NEW, 1)
    OUT.write_text(src, encoding="utf-8")
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
