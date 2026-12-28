"""FusedMoESharedExpertFwdOp — FusedMoE with shared expert support.

Combines routed experts (via FusedMoE) with the shared expert (SharedExpertMLPFwdOp).

Usage (single GPU, tp_size=1):
    op = FusedMoESharedExpertFwdOp(top_k=K)
    shared_out, routed_out = op(
        hidden, gating, w_gate_up, w_down,
        shared_w_gate_up=shared_w_gate_up,  # [2*F_s, H]
        shared_w_down=shared_w_down,         # [H, F_s]
    )

Usage (TP, tp_size>1):
    op = FusedMoESharedExpertFwdOp(top_k=K, tp_size=tp_size, tp_rank=tp_rank)
    # Pass complete weights; op shards them internally per tp_rank.
    # shared_out is a partial result — caller must all-reduce across TP ranks.
    shared_out_partial, routed_out = op(
        hidden, gating, w_gate_up, w_down,
        shared_w_gate_up=shared_w_gate_up,  # [2*F_s, H]  complete
        shared_w_down=shared_w_down,         # [H, F_s]   complete
    )
    # dist.all_reduce(shared_out_partial, group=tp_group)  ← caller's responsibility
    # Must use the TP process group, not the default group (important in EP/DP setups).
"""

from typing import ClassVar, Mapping, Optional

import torch

from tileops.backend import Target
from tileops.ops.moe.abc import FusedMoEExpertsModular, FusedMoEPrepareAndFinalize
from tileops.ops.moe.fused_moe import FusedMoE
from tileops.ops.moe.shared_expert_mlp import SharedExpertMLPFwdOp
from tileops.ops.op_base import Op

__all__ = ["FusedMoESharedExpertFwdOp"]


class FusedMoESharedExpertFwdOp(FusedMoE):
    """FusedMoE with shared expert support, optionally TP-aware.

    Extends FusedMoE to compute both shared and routed expert outputs. Passing the
    shared expert's weights enables it; the shared expert is the SharedExpertMLPFwdOp
    sub-op, which applies ``silu_and_mul``.

    The routed half routes as ``FusedMoEFwdOp``: with ``num_expert_group > 1`` the
    top-k is selected inside the ``topk_group`` best groups of consecutive experts,
    each scored by the sum of its two best biased scores when ``correction_bias`` is
    passed and by its best score otherwise; a group or an expert within 1e-5 relative
    plus 1e-6 absolute of the last one kept may be kept in its place, and the routed
    output is then that of the routing taken.
    ``routed_scaling_factor`` scales the routed output only, once.

    TP support (shared expert only):
        When tp_size > 1, the op shards the shared expert weights internally:
          - shared_w_gate_up [2*F_s, H] is split along dim=0 (ColumnParallel)
          - shared_w_down    [H, F_s]   is split along dim=1 (RowParallel)
        The returned shared_out is a partial sum; the caller must all-reduce
        across TP ranks. The routed expert path is not affected.

    Returns:
        (shared_output, routed_output): tuple of [T, H] tensors.
            shared_output is None when the shared weights are not passed.
            shared_output is a partial sum when tp_size > 1.
    """

    delegate_types: ClassVar[Mapping[str, type[Op]]] = {
        **FusedMoE.delegate_types,
        "shared_expert": SharedExpertMLPFwdOp,
    }

    def __init__(
        self,
        top_k: int,
        scoring_func: str = "softmax",
        renormalize: bool = False,
        routed_scaling_factor: float = 1.0,
        num_expert_group: int = 1,
        topk_group: int = 1,
        tp_size: int = 1,
        tp_rank: int = 0,
        *,
        activation: str = "silu_and_mul",
        target: Target = None,
        prepare_finalize: Optional[FusedMoEPrepareAndFinalize] = None,
        experts: Optional[FusedMoEExpertsModular] = None,
    ):
        """Build the op. Shapes and dtype are taken from each call.

        Args:
            top_k: K -- experts selected per token.
            scoring_func: "softmax" (Qwen3) or "sigmoid" (Kimi K2 / DeepSeek-V3).
            renormalize: Renormalize top-k weights to sum to 1.
            routed_scaling_factor: Multiplier on the routed expert output.
            num_expert_group: Groups of consecutive experts the routing is restricted
                by; must divide E. 1 selects over all experts. DeepSeek-V3: 8.
            topk_group: Groups kept per token, holding at least ``top_k`` experts.
                DeepSeek-V3: 4.
            tp_size: Tensor parallel world size. Default 1 (no TP).
            tp_rank: This rank's index in the TP group. Default 0.
            activation: Gated activation of the routed experts; the shared expert
                supports ``silu_and_mul`` only.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
            prepare_finalize: Override the PrepareAndFinalize implementation.
            experts: Override the Experts implementation.
        """
        self.top_k = top_k
        self.scoring_func = scoring_func
        self.renormalize = renormalize
        self.routed_scaling_factor = routed_scaling_factor
        self.num_expert_group = num_expert_group
        self.topk_group = topk_group
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.activation = activation
        self._settle_activation(experts)
        super().__init__(target=target)
        self._build_pipeline(prepare_finalize, experts)
        self._shared_expert = self.delegate_for("shared_expert", None)

    def forward(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        w_gate_up: torch.Tensor,
        w_down: torch.Tensor,
        correction_bias: Optional[torch.Tensor] = None,
        shared_w_gate_up: Optional[torch.Tensor] = None,
        shared_w_down: Optional[torch.Tensor] = None,
    ) -> tuple[Optional[torch.Tensor], torch.Tensor]:
        """Run shared + routed MoE FFN.

        Args:
            hidden_states: [T, H] input hidden states.
            gating_output: [T, E] gating logits.
            w_gate_up: [E, 2F, H] routed expert gate+up weights.
            w_down: [E, H, F] routed expert down weights.
            correction_bias: Optional [E] bias for Kimi K2 / DeepSeek-V3 routing.
            shared_w_gate_up: [2*F_s, H] shared expert gate+up weights (full); passing
                it enables the shared expert. When tp_size > 1, sharded along dim=0.
            shared_w_down: [H, F_s] shared expert down weight (full), passed with
                ``shared_w_gate_up``. When tp_size > 1, sharded along dim=1.

        Returns:
            (shared_output, routed_output): tuple of [T, H] tensors.
                shared_output is None when the shared weights are not passed, and a
                partial sum when tp_size > 1; the caller all-reduces across TP ranks.
        """
        shared_out = None
        split = None
        if shared_w_gate_up is not None:
            ffn = shared_w_down.shape[1]
            shard = ffn // self.tp_size
            if self.tp_size > 1:
                # ColumnParallel: rank r computes neurons [r*s, (r+1)*s), so it needs
                # gate[r*s:(r+1)*s] and up[r*s:(r+1)*s] concatenated into [2*s, H].
                lo, hi = self.tp_rank * shard, (self.tp_rank + 1) * shard
                gate_up = torch.cat(
                    [shared_w_gate_up[lo:hi], shared_w_gate_up[ffn + lo : ffn + hi]], dim=0
                ).contiguous()
                down = shared_w_down.narrow(1, lo, shard).contiguous()
            else:
                gate_up, down = shared_w_gate_up, shared_w_down
            if self.tp_size == 1:
                split = self._overlap_split(
                    hidden_states, w_gate_up, w_down, shared_w_down.shape[1]
                )
            if split is not None:
                return self._run_split_overlap(
                    split,
                    hidden_states,
                    gate_up,
                    down,
                    gating_output,
                    w_gate_up,
                    w_down,
                    correction_bias,
                )
            shared_out = self._shared_expert(hidden_states, gate_up, down)
        routed_out = self._routed(hidden_states, gating_output, w_gate_up, w_down, correction_bias)
        return shared_out, routed_out

    def _overlap_split(self, hidden_states, w_gate_up, w_down, shared_ffn):
        """Core split ``(shared_blocks, routed_blocks)`` for shared x routed overlap, or None.

        Round-7 route 1a.  Eligible only for the in-tree ascend staged pipeline
        with a single rank and a shared expert large enough that its compute
        time is a real fraction of the routed experts' weight streaming time.
        A shape-only cost model balances the shared expert's compute-limited
        time against the routed experts' bandwidth-limited time, with the routed
        time penalty of a narrower grid and a 10 % overlap contention margin.
        The decision depends on shapes only, so repeated calls take the same
        path and each kernel keeps its tiling (only the persistent grid changes).
        """
        if hidden_states.device.type != "npu":
            return None
        if self.tp_size != 1 or self.activation != "silu_and_mul":
            return None
        if hidden_states.dtype not in (torch.bfloat16, torch.float16):
            return None
        if type(self._shared_expert).__name__ != "SharedExpertMLPFwdOp":
            return None
        if type(self._experts).__name__ != "FusedMoEExpertsFwdOp":
            return None
        if type(self._prepare).__name__ != "MoEPrepareAndFinalizeNoDPEP":
            return None
        tokens, hidden = hidden_states.shape
        experts, two_ffn, _k = w_gate_up.shape
        routed_ffn = two_ffn // 2
        routes = tokens * self.top_k
        if routes <= 2 * experts:  # indexed small-route backend, not the staged GEMMs
            return None
        # cost model in ms on a 28-cube-core Ascend 950PR
        t_sh = (2.0 * tokens * 3.0 * shared_ffn * hidden) / 378e12 * 1e3
        if t_sh < 0.5:
            return None
        rpe = routes / experts
        active_frac = min(1.0, max(0.5, 1.05 - 0.0009 * experts))
        t_rt = (experts * active_frac * 3.0 * routed_ffn * hidden * 2) / 1.45e12 * 1e3
        t_rt = max(t_rt, 1.35 * (2.0 * routes * 3.0 * routed_ffn * hidden) / 378e12 * 1e3)
        slope = 2.5 * max(0.3, rpe / 42.0)
        serial = t_sh + t_rt
        best = None
        for cs in (2, 4, 6, 8, 10, 12, 14):
            cr = 28 - cs
            t_s = t_sh * 28.0 / cs
            t_r = t_rt + slope * (28.0 / cr - 1.0)
            est = max(t_s, t_r) * 1.10
            if best is None or est < best[0]:
                best = (est, cs, cr)
        if best is None or best[0] > serial * 0.95:
            return None
        return (best[1], best[2])

    def _run_split_overlap(
        self,
        split,
        hidden_states,
        gate_up,
        down,
        gating_output,
        w_gate_up,
        w_down,
        correction_bias,
    ):
        """Run the shared expert on a side stream while the routed pipeline runs.

        The shared expert does not depend on the routing.  Its op call is made
        first (stage/signature bookkeeping) but its kernels are deferred until
        the routed pipeline has finished its pre-permute: then they run on a
        side stream with ``cs`` cube blocks while the routed kernels take ``cr``
        on the current stream.  Only the persistent grid changes; the current
        stream waits for the side stream before returning.
        """
        from tileops.kernels.ascend.moe import grouped_gemm as _grouped_gemm
        from tileops.kernels.ascend.moe import shared_expert_kernel as _shared_kernel

        cs, cr = split
        if getattr(self, "_split_stream", None) is None:
            self._split_stream = torch.npu.Stream()
        side = self._split_stream
        main_stream = torch.npu.current_stream()
        holder = {
            "deferred": None,
            "launched": False,
            "launch": None,
            "wait": None,
            "ev_done": None,
        }

        def _launch():
            ev_start = main_stream.record_event()
            with torch.npu.stream(side):
                side.wait_event(ev_start)
                holder["deferred"]()
                holder["ev_done"] = side.record_event()

        def _wait():
            main_stream.wait_event(holder["ev_done"])

        holder["launch"] = _launch
        holder["wait"] = _wait
        prev_grid = _shared_kernel._GRID_OVERRIDE
        prev_blocks = _grouped_gemm._BLOCKS_OVERRIDE
        _shared_kernel._GRID_OVERRIDE = cs
        _grouped_gemm._BLOCKS_OVERRIDE = cr
        try:
            self._shared_expert._defer_launch = holder
            try:
                shared_out = self._shared_expert(hidden_states, gate_up, down)
            finally:
                self._shared_expert._defer_launch = None
            self._experts._split_hook = holder
            try:
                routed_out = self._routed(
                    hidden_states, gating_output, w_gate_up, w_down, correction_bias
                )
            finally:
                self._experts._split_hook = None
        finally:
            _shared_kernel._GRID_OVERRIDE = prev_grid
            _grouped_gemm._BLOCKS_OVERRIDE = prev_blocks
        if not holder["launched"]:
            _launch()
            _wait()
        return shared_out, routed_out
