"""Experimental Amax lowering for OpenTileAS 999069b7 AlignV2 input moves."""
import re

_KERNEL = re.compile(r"^define [^\n]*ptc_kernel void @_amax(?:_partial)?\([^\n]*\{\n.*?^\}", re.M | re.S)
_MOV = re.compile(
    r"^([ \t]*call void @llvm\.hivm\.MOV\.OUT\.TO\.UB\.ALIGN\.V2\.(?:bf16|f16|f32)\.DV)"
    r"\(ptr addrspace\(6\) (%[\w.]+|null|inttoptr \(i64 \d+ to ptr addrspace\(6\)\)), "
    r"ptr addrspace\(1\) (%[\w.]+), i64 (\d+), i64 (\d+)\)$", re.M)
_IDX = "call i64 @llvm.hivm.GET.BLOCK.IDX()"
_MASK = (1 << 21) - 1
_SELECT = 1 << 58


def bypass(ll):
    """Use the dav-c310-vec load hint NOTALLOC_KEEP for single-use GM reads.

    OpenTileAS packs AlignV2 directly. In CANN 9.2.0 a comparison of two
    copy_gm_to_ubuf_align_v2 loads gives exactly 4 << 60 for this hint.
    """
    seen = 0
    def hint(m):
        nonlocal seen
        prefix, value, suffix = m.groups()
        seen += 1
        if value.isdecimal():
            assert int(value) < (1<<60)
            return prefix + str(int(value) | (4<<60)) + suffix
        assert value in ("%readcfg", "%cfg", "%lanecfg")
        name = f"%l2hint{seen}"
        return f"  {name} = or i64 {value}, {4<<60}\n" + prefix + name + suffix
    ll = re.sub(r"^(  call void @llvm\.hivm\.MOV\.OUT\.TO\.UB\.ALIGN\.V2\.[^\n]+, i64 )([%\w]+)(, i64 [%\w]+\))$",hint,ll,flags=re.M)
    assert seen == ll.count("call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.") > 0
    return ll


def transform(ll: str, mode: str) -> tuple[str, int]:
    """Return the module and number of original DMA sites replaced."""
    if mode not in ("bulk", "stripe"):
        raise ValueError(mode)
    changed = 0

    def move(match):
        nonlocal changed
        call, ub, gm, cfg, strides = match.groups()
        cfg = int(cfg)
        count, size = (cfg >> 4) & _MASK, (cfg >> 25) & _MASK
        # DMAConfig.h: zero padding, normal data selection and dense strides.
        total = count * size
        if (cfg != _SELECT | (size << 25) | (count << 4)
                or int(strides) != (size << 40) | size
                or size % 32 or not 0 < total <= _MASK):
            return match[0]
        if mode == "bulk":
            if count == 1:
                return match[0]
            changed += 1
            return (f"{call}(ptr addrspace(6) {ub}, ptr addrspace(1) {gm}, "
                    f"i64 {_SELECT | (total << 25) | 16}, i64 {(total << 40) | total})")

        if total % 4096:
            return match[0]
        # Each move covers half of every 4 KiB pair in the same UB position.
        # Both are in the original MTE2 interval before its existing SET.
        p = f"%ot.dma.{changed}"
        changed += 1
        cfg = _SELECT | (2048 << 25) | ((total // 4096) << 4)
        stride = (4096 << 40) | 4096
        lines = [f"  {p}.index = {_IDX}", f"  {p}.odd = and i64 {p}.index, 1",
                 f"  {p}.off0 = shl i64 {p}.odd, 11", f"  {p}.off1 = xor i64 {p}.off0, 2048"]
        for i in (0, 1):
            lines += [f"  {p}.ub{i} = getelementptr i8, ptr addrspace(6) {ub}, i64 {p}.off{i}",
                      f"  {p}.gm{i} = getelementptr i8, ptr addrspace(1) {gm}, i64 {p}.off{i}",
                      f"{call}(ptr addrspace(6) {p}.ub{i}, ptr addrspace(1) {p}.gm{i}, "
                      f"i64 {cfg}, i64 {stride})"]
        return "\n".join(lines)

    def kernel(match):
        if mode == "stripe" and (_IDX not in match[0] or "%ot.dma." in match[0]):
            return match[0]
        return _MOV.sub(move, match[0])

    return _KERNEL.sub(kernel, ll), changed
