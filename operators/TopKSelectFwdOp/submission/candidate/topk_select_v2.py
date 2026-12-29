"""Ascend 950 (A5 / dav-3510) 宽行 TopKSelectFwdOp 单趟粗筛 kernel（vec-b v2）。

代表用例 ``prefill-k2048``：index_score (1,32768,65536,1)、topk=2048 ⇒ 32768 行 ×
65536 列 fp32。旧 SIMD kernel（``topk_select_simd.py``）的门是 k<=64 且 2n<=65535，
该形状两道全撞 ⇒ 一直走 torch.topk（实测 60.4 ms / MBU 9.3%）。

本文件只做**一趟 HBM 读 + 候选池压实**（8.6 GB 只读一遍），精确选择交给 host 侧
对小池子做 ``torch.topk``（实测 (32768,2432) 池 topk-2048 只要 1.5 ms）：

1. **阈值先行**：候选压实需要下界阈值 tp（保证 count(x>=tp)>=k）。host 侧对每个
   block 的第一行取 1/4 行（4 块分散采样）估 k*1.2 分位点，写成 ``Tp[blocks]``。
   比 k 低约 4σ，避免 C<k；池宽 PC = 1.45k 再给 4σ 上界。
2. **流式压实**：每个 128 元素块 11 条向量指令——``vld2(DINTLV_B16)`` 拆出
   (低16位, 高16位=bf16 截断)，``vcmp(hi>=tp)`` -> ``vusqz`` 前缀 rank ->
   3 条 ``vscatter``（原始下标 / 低半 / 高半）。DMA 按 slab 分块 + 2 级流水。
3. **落盘**：UB 里 ``vintlv(lo,hi)`` 逐位重建 fp32 值，连同零扩展下标 DMA 到
   ``PV (rows,PC) / PI (rows,PC)``。池空槽预涂 -inf，永不被 topk 选中。
4. 候选数 C 写 ``Info[row]``；C<k 或 C>PC 时 host 对该行回退 torch.topk。

带宽：必需字节 8858.6 MB（只读一遍 index_score）。当卡 1601.6 GB/s
⇒ 100% MBU = 5.53 ms、50% MBU = 11.07 ms。本 kernel 的纯 DMA 地板 ≈ 6.1 ms。

**2026-11-30：DMA 分块大小是这条达标线上最后一个杠杆。**
`SLAB`（每次 DMA 的 fp32 元素数）2048(8 KB) → 4096(16 KB) → 8192(32 KB) 实测
11.119 → 9.491 → 9.064 ms（MBU 49.7% → 59.2% → 61.0%，分母 1602.5 GB/s）。
每 block 每行的 DMA 次数 32 → 8，单次 8 KB → 32 KB；向量指令总数不变，所以
这是纯 DMA 效率（aiv 忙周期 9.6e8 → 7.9e8，剩下的是 9530 MB / 6.7 ms ≈ 1420 GB/s，
已接近 copy 天花板 1439 GB/s）。UB 占用：xb 32 KB/级 × PIPE=3 + 3×guard×2 B ≈ 181 KB。
"""

from __future__ import annotations

import functools
import os
from typing import ClassVar

import torch

import tilelang
import tilelang.ascend.language as T

from tileops.kernels.attention.topk_select import (
    TopKSelectCall,
    TopKSelectFwdInterface,
)
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendTopKSelectV2Kernel", "supports"]

CH = 128  # 一个 b16x128 向量覆盖的 fp32 元素数
POS = "POS_LOWEST"
SLAB_ENV = int(os.environ.get("TOPKV2_SLAB", "0"))  # 0 = 自适应（最大可整除者优先）
# 每次 DMA 的 fp32 元素数。**这是 2026-11-30 最大的一个杠杆**：8 KB(2048) -> 32 KB(8192)
# 让 DMA 变连续，prefill-k2048 实测 11.119 -> 9.064 ms（MBU 49.7% -> 61.0%），
# 因为每个 block 每行的 DMA 次数从 32 降到 8、单次 8 KB 升到 32 KB。
SLAB_CHOICES = (8192, 4096, 2048, 1024, 512, 256, 128)


def slab_for(n: int) -> int:
    """选每次 DMA 的 fp32 元素数（须整除 n，且为 CH 的倍数）；0 = 本 kernel 不支持该 n。"""
    for s in ((SLAB_ENV,) if SLAB_ENV else SLAB_CHOICES):
        if s % CH == 0 and n % s == 0:
            return s
    return 0


SAMP = 4096  # 采样块大小（4 块拼成 1/4 行）
PIPE = int(os.environ.get("TOPKV2_PIPE", "3"))  # lead 2026-11-28: 2->3，实测 11.171 -> 11.112 ms（+0.5%）
KMAX = 2048
NMAX = 65536
BLOCKS = int(os.environ.get("TOPKV2_BLOCKS", "0"))  # 0 = 自动（256/128/64/...）
DEBUG = bool(os.environ.get("TOPKV2_DEBUG", "0") == "1")
GEO = float(os.environ.get("TOPKV2_GEO", "1.25"))  # 候选池宽度 / k
# 1.45 -> 1.25（lead 2026-11-27 22:24）：C ≈ k + 4σ、σ ≈ 1.07√k ≈ 48，池宽 2560 仍有 10σ 余量；
# 池变窄直接省掉池 topk 与 gather 的流量：11.373 → 11.100 ms（MBU 49.44% → 50.66%，代表用例达标）。
# 1.15（pc=2432）反而退到 11.166 ms：余量变薄后出现整行回退（窗口内 kernel 数 16 vs 7）。


def _i16(v: int) -> int:
    v &= 0xFFFF
    return v if v < 0x8000 else v - 0x10000


def pool_for(k: int) -> int:
    """候选池宽度（128 的倍数）。"""
    return int((k * GEO + CH - 1) // CH * CH)


def _blocks_for(rows: int, n: int) -> int:
    forced = BLOCKS
    if forced and rows % forced == 0 and rows // forced >= 2:
        return forced
    for blocks in (256, 128, 64, 32, 16, 8, 4, 2, 1):
        if rows % blocks == 0 and rows // blocks >= 2:
            return blocks
    return 1


def supports(call: TopKSelectCall) -> bool:
    if call.kv_group != 1 or call.dtype != torch.float32 or call.out_dtype != torch.int32:
        return False
    n, k, rows = call.seq_len_kv, call.topk, call.batch * call.seq_len
    if k <= 0 or k > KMAX:
        return False
    if not slab_for(n) or n % CH or n > NMAX or n % SAMP or pool_for(k) >= n:
        return False
    return rows % _blocks_for(rows, n) == 0


@functools.lru_cache(maxsize=8)
def _topk_coarse(rows: int, n: int, k: int, blocks: int):
    slab = slab_for(n)
    pc = pool_for(k)
    NSLAB = n // slab
    NCH = slab // CH
    NSTEP = rows // blocks
    guard = pc + slab  # 槽位守卫带：slab 级 clamp 后单 slab 内越界上限
    NPG = pc // CH

    @T.prim_func
    def main(
        XB: T.Tensor((rows, 2 * n), "bfloat16"),
        Tp: T.Tensor((blocks,), "float32"),
        PV: T.Tensor((rows, pc), "float32"),
        PI: T.Tensor((rows, pc), "int32"),
        Info: T.Tensor((rows,), "int32"),
    ):
        # 让 tilelang 的 nonlocals 捕获拿到 rows/n（它只收函数体真正引用到的外层名）
        _dims = (rows, n, blocks, pc)
        with T.Kernel(blocks) as bx:
            xb = T.alloc_shared((2 * slab,), "bfloat16")
            cidx = T.alloc_shared((guard,), "uint16")
            clo = T.alloc_shared((guard,), "uint16")
            chi = T.alloc_shared((guard,), "uint16")
            pvb = T.alloc_shared((pc,), "float32")
            pib = T.alloc_shared((pc,), "int32")
            infb = T.alloc_shared((64,), "int32")
            stf = T.alloc_shared((4,), "float32")
            stc = T.alloc_shared((CH,), "int16")
            strc = T.alloc_shared((CH,), "int16")
            T.copy(Tp[bx : bx + 1], stf[0:1])

            for step in T.serial(NSTEP):
                row = step * blocks + bx
                # ---- 池空槽预涂 -inf：chi=0xFF80, clo=0 => 位型 0xFF800000 = -inf
                with T.SimdVF():
                    m16 = T.simd.pset(16)
                    h80 = T.simd.vdup(T.uint16(0xFF80), "uint16", m16)
                    z16u = T.simd.vdup(T.uint16(0), "uint16", m16)
                    z16i = T.simd.vdup(T.int16(0), "int16", m16)
                    T.simd.vsts(stc[0], z16i, m16)
                    T.simd.vsts(strc[0], T.simd.vci(0, "int16"), m16)
                    for u in T.serial(NPG):
                        T.simd.vsts(chi[u * CH], h80, m16)
                        T.simd.vsts(clo[u * CH], z16u, m16)
                        T.simd.vsts(cidx[u * CH], z16u, m16)

                # ---- 1) 流式 DMA + 压实
                for s in T.Pipelined(NSLAB, num_stages=max(1, PIPE)):
                    T.copy(XB[row, 2 * s * slab : 2 * (s + 1) * slab], xb[: 2 * slab])
                    with T.SimdVF():
                        m16 = T.simd.pset(16)
                        one16 = T.simd.vdup(T.int16(1), "int16", m16)
                        zero16 = T.simd.vdup(T.int16(0), "int16", m16)
                        idx127 = T.simd.vdup(T.int16(127), "int16", m16)
                        pcv = T.simd.vdup(T.int16(pc), "int16", m16)
                        tp = T.simd.vld(stf[0], dist="BRC_B32")
                        tpb = T.simd.vdupv(
                            T.simd.vcvt(tp, "bfloat16", round="ROUND_Z"), m16, POS
                        )
                        ramp = T.simd.alloc_local((1,), "int16")
                        ramp[0] = T.simd.vld(strc[0])
                        acc = T.simd.alloc_local((1,), "int16")
                        acc[0] = T.simd.vmin(
                            T.simd.vld(stc[0], dist="BRC_B16"), pcv, m16
                        )
                        for c in T.serial(NCH):
                            pair = T.simd.vld2(xb[c * 2 * CH], dist="DINTLV_B16")
                            keep = T.simd.vcmp(pair[1], tpb, m16, op="ge")
                            rank = T.simd.vusqz(keep, "int16")
                            addr = T.simd.vadd(acc[0], rank, m16)
                            T.simd.vscatter(
                                T.reinterpret(
                                    T.simd.vadds(ramp[0], T.int16(c * CH), m16),
                                    "uint16x128",
                                ),
                                cidx[0],
                                T.reinterpret(addr, "uint16x128"),
                                keep,
                            )
                            T.simd.vscatter(
                                T.reinterpret(pair[0], "uint16x128"),
                                clo[0],
                                T.reinterpret(addr, "uint16x128"),
                                keep,
                            )
                            T.simd.vscatter(
                                T.reinterpret(pair[1], "uint16x128"),
                                chi[0],
                                T.reinterpret(addr, "uint16x128"),
                                keep,
                            )
                            acc[0] = T.simd.vselr(
                                T.simd.vadd(
                                    addr,
                                    T.simd.vsel(one16, zero16, keep),
                                    m16,
                                ),
                                idx127,
                            )
                        ramp[0] = T.simd.vadds(ramp[0], T.int16(slab), m16)
                        T.simd.vsts(strc[0], ramp[0], m16)
                        T.simd.vsts(stc[0], acc[0], m16)

                # ---- 2) 池落盘：uint16 分量 -> fp32 值 / int32 下标
                with T.SimdVF():
                    m16 = T.simd.pset(16)
                    full = T.simd.pset(32)
                    one_mask = T.simd.pset(32, "PAT_VL1")
                    z16u = T.simd.vdup(T.uint16(0), "uint16", m16)
                    for u in T.serial(NPG):
                        g = T.simd.vintlv(
                            T.simd.vld(clo[u * CH]), T.simd.vld(chi[u * CH])
                        )
                        T.simd.vsts(
                            pvb[u * CH], T.reinterpret(g[0], "float32x64"), full
                        )
                        T.simd.vsts(
                            pvb[u * CH + 64], T.reinterpret(g[1], "float32x64"), full
                        )
                        io = T.simd.vintlv(T.simd.vld(cidx[u * CH]), z16u)
                        T.simd.vsts(
                            pib[u * CH], T.reinterpret(io[0], "int32x64"), full
                        )
                        T.simd.vsts(
                            pib[u * CH + 64], T.reinterpret(io[1], "int32x64"), full
                        )
                    T.simd.vsts(
                        infb[0],
                        T.simd.vcvt(
                            T.simd.vld(stc[0], dist="BRC_B16"), "int32", part=0
                        ),
                        one_mask,
                        dist="ONEPT_B32",
                        extent=1,
                    )
                T.copy(pvb[:pc], PV[row, :pc])
                T.copy(pib[:pc], PI[row, :pc])
                T.copy(infb[:1], Info[row : row + 1])

    return tilelang.compile(main, target="ascend", out_idx=[2, 3, 4])


class AscendTopKSelectV2Kernel(Kernel, TopKSelectFwdInterface):
    """宽行单趟粗筛（候选池）kernel + host 侧小池 topk。"""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None
    # 采样成本 ~0.19 ms（8.6 GB 只读一遍要 8.6 ms，这 2% 值 1.0% 的达标线，所以可调）：
    # 行数决定估计精度（误差按 1/sqrt(NSAMP) 收敛），元素数决定分位点分辨率（j=round((k+4.6σ)·SEG/n)）。
    # 实测：SEG 256（分辨率变粗、阈值偏紧）会让 86 行 C<k 回退、整体慢 2.5% ⇒ SEG 必须留 1024；
    # NSAMP 可以降（只影响平均精度，离回退余量还有 5σ），用 env 做扫描用。
    NSAMP = int(os.environ.get("TOPKV2_NSAMP", "128"))  # 采样行数（估初始阈值）
    SEG = int(os.environ.get("TOPKV2_SEG", "4096"))  # 每行采样元素数
    # 2026-11-30：这两个数从 32/1024 调回 128/4096。原因不是精度不足而是**方差**。
    # C（每行候选数）的横向 σ ≈ 46.6（实测），池宽 pc=2560 只给 k=2048 留 ±4.4σ：
    # 只有 meanC 落在 [2253, 2355] 才可能一行都不回退。32 行 × 1024 元素的估计量
    # 自身噪声约 ±100（5 次抽样 meanC = 2251/2099/2371/2290/2212），落到窗口外的概率
    # ~40%，而一次回退要付 ~1.9 ms（大行宽 topk 在本机是病态慢）⇒ 11.09 → 10.92 ms。
    # 128 行 × 4096 元素把噪声压到 ~±17，同时把分位点目标从 k+4.6σ 挪到 k+5.33σ
    # （= 池宽中点 2304），两侧各留 ~2.6σ 余量。
    QK = 5.33  # 目标分位点 = k + QK·σ，σ = 1.07·√k
    # 抢占 "ascend" 基 kernel 的派发；本 kernel 服务不了的形状由 refusal 退回基 kernel
    preferred_over: ClassVar[frozenset[str]] = frozenset({"ascend"})

    @classmethod
    def refusal(cls, call: TopKSelectCall) -> str | None:
        if not supports(call):
            return "unsupported shape for the wide-row single-pass coarse top-k"
        return None

    def __init__(self, call: TopKSelectCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(
            device_index=call.device.index if call.device is not None else None
        )
        self.call = call
        self.rows = call.batch * call.seq_len
        self.n = call.seq_len_kv
        self.k = call.topk
        self.pc = pool_for(self.k)
        self.blocks = _blocks_for(self.rows, self.n)
        self.kernel = _topk_coarse(self.rows, self.n, self.k, self.blocks)

    def _init_tp(self, flat: torch.Tensor) -> torch.Tensor:
        """阈值先行：前 NSAMP 行各取前 SEG 个元素 -> 排序取分位点 -> 均值 -> 全 block 同一阈值。

        σ 是同一阈值在另一行上的超出数的 1σ ≈ 1.07·√k（行间波动，不可消除；实测
        std(C) = 46.6，k=2048 时与 1.07√k = 48.4 吻合）。取 k+QK·σ 的分位点，
        QK=5.33 让 meanC 落在池宽中点 (k+pc)/2 = 2304，两侧各留 ~2.6σ 给估计噪声。
        **这里要控的是估计量的方差而不是均值**：128 行 × 4096 元素的噪声 ~±17，
        32 行 × 1024 元素是 ~±100，而可用窗口只有 ±51 —— 后者约 40% 的运行会掉出去。

        **踩过的坑（不要重犯）**：本机 CANN 9.1 在这几个 op 上会挂死（>300 s，
        Vector core timeout）——device 上的 ``torch.topk``（行数少 + k<<n，如
        (16,16384,k568)/(1024,4096,k153)）、``Tensor.nonzero()``。所以这里只用
        ``sort``+``mean``，fallback 判空用 ``sum`` 而不是 ``nonzero``。
        """
        blocks, n, k = self.blocks, self.n, self.k
        nr = min(self.NSAMP, flat.shape[0])
        seg = min(self.SEG, n)
        j = max(1, int(round((k + self.QK * 1.07 * (k ** 0.5)) * seg / n)))
        j = min(j, seg)
        sv = flat[:nr, :seg].sort(dim=-1, descending=True).values[:, j - 1]
        return sv.mean().expand(blocks).contiguous()

    def forward(
        self, index_score: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor
    ) -> torch.Tensor:
        call = self.call
        rows, n, k, pc = self.rows, self.n, self.k, self.pc
        flat = index_score.contiguous().view(rows, n)
        tp = self._init_tp(flat)
        if DEBUG: print('[v2] tp done', float(tp[0]), flush=True)
        pv, pi, info = self.kernel(flat.view(torch.bfloat16), tp)
        if DEBUG: print('[v2] coarse done', flush=True)
        sel = torch.topk(pv, k, dim=-1, sorted=False).indices
        if DEBUG: print('[v2] topk done', flush=True)
        out = torch.gather(pi, 1, sel)
        if DEBUG: print('[v2] gather done', flush=True)
        # 行级异常检测在 CPU 上做：本机 CANN 的 device 归约/sum/nonzero 会偶发挂死
        ic = info.to("cpu")
        nbad = int(((ic < k) | (ic > pc)).sum())
        if DEBUG:
            f = ic.float()
            print('[v2] info meanC', int(f.mean().item()), 'std', float(f.std().item()),
                  'min', int(ic.min().item()), 'max', int(ic.max().item()),
                  'nlow', int((ic < k).sum()), 'nhigh', int((ic > pc).sum()),
                  'nbad', nbad, flush=True)
        if nbad:
            badmask = (info < k) | (info > pc)
            # 只在异常行上回退（少量行）：CPU 侧取索引，避开 device nonzero。
            # 用 sort 而不是 topk：本机 CANN 对「行数少 + k<<n」的 topk 是病态慢
            # （(4,65536,k=2048) 一次要 ~1.9 ms，等于整条达标线的两倍），
            # sort 只按全行宽排序、取前 k 列，同一次回退 ~0.2 ms，契约完全一样（值多重集）。
            bad = badmask.to("cpu").nonzero().flatten().to(flat.device)
            ref = flat[bad].sort(dim=-1, descending=True).indices[:, :k]
            out[bad] = ref.to(out.dtype)
        return out.view(call.batch, call.seq_len, 1, k).to(call.out_dtype).contiguous()


from tileops.backend import register_kernel_type as _rkt  # noqa: E402

# 注册即可生效（任何 import 本模块的进程都会把 v2 加进 TopKSelectFwdOp 的派发，
# 由 preferred_over={"ascend"} 抢占）。生产侧只需在入口模块 import 本文件。
_rkt("TopKSelectFwdOp", "ascend-v2", AscendTopKSelectV2Kernel)
