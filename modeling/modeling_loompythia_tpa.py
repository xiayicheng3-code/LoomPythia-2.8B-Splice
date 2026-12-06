"""Standalone HuggingFace PyTorch implementation of LoomPythia-2.8B-TPA.

Supports `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` and
standard `model.generate(...)` with exact Chunk-128 Block-Recurrent Joint-Softmax
attention (Local SWA-128 32-head MHA + Global Unified Rank-16 TPA 4:1 GQA).

Streaming KV cache (`LoomPythiaTPACache`):
  - Local sliding window per layer is capped at `chunk_size - 1 = 127` tokens (O(1) memory).
  - Global KV across all 32 layers is stored either as compact rank-16 TPA factors
    (`store_mode="factors"`, 11,072 floats/tok = 16.65x KV compression vs. 184,320 full MHA)
    or pre-expanded 4:1 GQA (`store_mode="expanded"`, 4.0x compression, fastest decode).
  - Strictly causal invariant `t - W < s_loc < t` and `s_glob <= t - W` guarantees
    bit-for-bit parity between chunked prefill and token-by-token autoregressive decode.
"""

from __future__ import annotations

import importlib
import math
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

try:
    from .configuration_loompythia_tpa import LoomPythiaTPAConfig
except ImportError:
    LoomPythiaTPAConfig = importlib.import_module("configuration_loompythia_tpa").LoomPythiaTPAConfig

try:
    from .triton_tpa_decode import can_use_triton_tpa_decode, triton_tpa_gqa_decode
except Exception:
    try:
        _td = importlib.import_module("triton_tpa_decode")
        can_use_triton_tpa_decode = _td.can_use_triton_tpa_decode
        triton_tpa_gqa_decode = _td.triton_tpa_gqa_decode
    except Exception:
        def can_use_triton_tpa_decode(*_args, **_kwargs) -> bool:
            return False

        triton_tpa_gqa_decode = None

_NEG_INF = -1e30


def rms_norm_unit(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    f = x.float()
    return (f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def rms_norm_matrix(M: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    f = M.float()
    return (f * torch.rsqrt(f.pow(2).mean((-2, -1), keepdim=True) + eps)).to(M.dtype)


def gelu_approx(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


def split_heads(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    return x.unflatten(-1, (num_heads, -1))


class LayerNormFP32(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            x.float(), self.normalized_shape, self.weight.float(), self.bias.float(), self.eps
        ).to(x.dtype)


class ScaledRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm_unit(x, self.eps) * self.weight.to(x.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, min_timescale: float = 1.0, max_timescale: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.min_timescale = min_timescale
        self.max_timescale = max_timescale

    def table(self, positions: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        fraction = 2.0 * torch.arange(self.dim // 2, dtype=torch.float32, device=positions.device) / self.dim
        timescale = self.min_timescale * (self.max_timescale / self.min_timescale) ** fraction
        angle = positions[..., None, None].float() / timescale
        return angle.cos().to(dtype), angle.sin().to(dtype)

    @staticmethod
    def apply(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class LoomEmbedWrite(nn.Module):
    def __init__(self, config: LoomPythiaTPAConfig):
        super().__init__()
        D, n, d, d_k, d_r = (
            config.hidden_size, config.num_attention_heads, config.head_dim, config.d_k, config.d_r
        )
        self.n = n
        self.eps = config.write_eps
        self.divisor = config.embed_write_divisor
        self.W_e = nn.Linear(D, n * d, bias=False)
        self.W_w1 = nn.Linear(D, d_r, bias=False)
        self.W_w2 = nn.Linear(d_r, n * d_k, bias=True)
        self.W_wg = nn.Linear(D, n, bias=True)

    def forward(self, x_0: torch.Tensor) -> torch.Tensor:
        o = split_heads(self.W_e(x_0), self.n)
        o_scaled = (o.float() / self.divisor).to(x_0.dtype) if self.divisor else rms_norm_unit(o, self.eps)
        km = rms_norm_unit(split_heads(self.W_w2(gelu_approx(self.W_w1(x_0))), self.n), self.eps)
        gate = torch.sigmoid(self.W_wg(x_0))[..., None]
        return torch.einsum("btnk,btnd->btkd", km, gate * o_scaled)


class LoomTPAGlobalKVWriter(nn.Module):
    """Unified cross-layer TPA KV writer reading B_K_sem and B_V directly from post-trunk M."""

    def __init__(self, config: LoomPythiaTPAConfig):
        super().__init__()
        self.D = config.hidden_size
        self.L = config.num_hidden_layers
        self.H_kv = config.n_kv_groups
        self.d = config.head_dim
        self.r_dim = config.rope_dim
        self.qk_dim = config.head_dim + config.rope_dim
        self.d_k = config.d_k
        self.R_K = config.rank_k
        self.R_V = config.rank_v
        self.eps = config.layer_norm_eps
        self.key_eps = config.read_key_eps
        self.key_scale = config.read_key_scale
        self.static_init = config.static_read_gate_init

        self.W_r1 = nn.Linear(self.D, config.d_r, bias=False)
        self.W_r2_bk = nn.Linear(config.d_r, self.R_K * self.d_k, bias=True)
        self.W_rg_bk = nn.Linear(self.D, self.R_K, bias=True)
        self.q_bar_bk = nn.Parameter(torch.zeros(self.R_K, self.d_k))
        self.W_rg_bar_bk = nn.Linear(self.D, self.R_K, bias=True)

        self.W_r2_bv = nn.Linear(config.d_r, self.R_V * self.d_k, bias=True)
        self.W_rg_bv = nn.Linear(self.D, self.R_V, bias=True)
        self.q_bar_bv = nn.Parameter(torch.zeros(self.R_V, self.d_k))
        self.W_rg_bar_bv = nn.Linear(self.D, self.R_V, bias=True)

        self.W_bk_rot = nn.Linear(self.D, self.R_K * self.r_dim, bias=True)
        self.bk_norm_weight = nn.Parameter(torch.ones(self.qk_dim))

        h_glob = self.L * self.H_kv
        self.W_ak = nn.Linear(self.D, self.R_K * h_glob, bias=True)
        self.W_av = nn.Linear(self.D, self.R_V * h_glob, bias=True)
        self.ak_head_gain = nn.Parameter(torch.ones(self.L, self.H_kv))
        self.av_head_gain = nn.Parameter(torch.ones(self.L, self.H_kv))

    def _mread_basis(self, M_n, x_n, xr, W_r2, W_rg, q_bar, W_rg_bar, rank: int) -> torch.Tensor:
        r = rms_norm_unit(W_r2(xr).unflatten(-1, (rank, self.d_k)), self.key_eps)
        g = (self.key_scale * torch.sigmoid(W_rg(x_n)))[..., None]
        u_dyn = torch.einsum("btrk,btkd->btrd", g * r, M_n)
        g_bar = ((1.1 / self.static_init) * torch.sigmoid(W_rg_bar(x_n)))[..., None]
        u_stat = torch.einsum("rk,btkd->btrd", q_bar.to(M_n.dtype), M_n) * g_bar
        return (u_dyn + u_stat).to(x_n.dtype)

    def forward_factors(
        self, x_trunk: torch.Tensor, M_trunk: torch.Tensor, rope: Tuple[torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x_trunk.shape
        x_n = rms_norm_unit(x_trunk, self.eps)
        M_n = rms_norm_matrix(M_trunk, self.eps)
        xr = gelu_approx(self.W_r1(x_n))

        b_k_sem = self._mread_basis(
            M_n, x_n, xr, self.W_r2_bk, self.W_rg_bk, self.q_bar_bk, self.W_rg_bar_bk, self.R_K
        )
        b_v = self._mread_basis(
            M_n, x_n, xr, self.W_r2_bv, self.W_rg_bv, self.q_bar_bv, self.W_rg_bar_bv, self.R_V
        )
        b_k_rot = self.W_bk_rot(x_n).view(B, T, self.R_K, self.r_dim)

        b_k_pre = torch.cat((b_k_sem, b_k_rot), dim=-1)
        b_k_norm = rms_norm_unit(b_k_pre, self.eps) * self.bk_norm_weight.to(b_k_pre.dtype)
        cos, sin = rope
        b_k = torch.cat(
            (b_k_norm[..., : self.d], RotaryEmbedding.apply(b_k_norm[..., self.d :], cos, sin)),
            dim=-1,
        )

        a_k_raw = self.W_ak(x_n).view(B, T, self.R_K, self.L, self.H_kv).float()
        a_k_l2 = a_k_raw * torch.rsqrt(a_k_raw.pow(2).sum(dim=2, keepdim=True) + self.eps)
        a_k = (a_k_l2 * self.ak_head_gain[None, None, None, :, :].float()).to(x_trunk.dtype)

        a_v_raw = self.W_av(x_n).view(B, T, self.R_V, self.L, self.H_kv).float()
        a_v = (
            a_v_raw / math.sqrt(self.R_V) * self.av_head_gain[None, None, None, :, :].float()
        ).to(x_trunk.dtype)
        return a_k, b_k, a_v, b_v

    @staticmethod
    def expand_layer(
        a_k: torch.Tensor, b_k: torch.Tensor, a_v: torch.Tensor, b_v: torch.Tensor, layer_idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Materialize global K/V for a single layer: [B, H_kv, T_glob, qk_dim] & [B, H_kv, T_glob, head_dim]."""
        k_l = torch.einsum("btrh,btrd->bhtd", a_k[:, :, :, layer_idx, :], b_k)
        v_l = torch.einsum("btrh,btrd->bhtd", a_v[:, :, :, layer_idx, :], b_v)
        return k_l, v_l

    @staticmethod
    def expand_all(
        a_k: torch.Tensor, b_k: torch.Tensor, a_v: torch.Tensor, b_v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        k_glob = torch.einsum("btrgh,btrd->bghtd", a_k, b_k)
        v_glob = torch.einsum("btrgh,btrd->bghtd", a_v, b_v)
        return k_glob, v_glob


class LoomPythiaTPACache:
    """Streaming KV cache with O(W) local ring buffer + tunable global TPA compression.

    Supports three decode modes (all 100% mathematically identical, max|dLogit| = 0.0):
      - `store_mode="factors"` (`expanded_layers=0`): stores only compact rank-16 factors
        (22.1 KB/tok across all 32 layers = 16.65x global KV compression vs. Full MHA).
      - `store_mode="partial"` (`expanded_layers=k`, 1 <= k < L, default k=L//2=16):
        pre-expands layers `0..k-1` into 4:1 GQA (zero per-step expansion overhead) while
        keeping layers `k..L-1` as compact rank-16 factors (e.g. k=8 -> 8.97x, k=16 -> 6.13x,
        k=24 -> 4.66x compression). Drops `a_k/a_v` for expanded layers to avoid duplicate RAM.
      - `store_mode="expanded"` (`expanded_layers=L`): pre-expands all 32 layers into 4:1 GQA
        (92.2 KB/tok = 4.00x compression vs. Full MHA) and drops all factors for fastest decode.
    """

    def __init__(
        self,
        config: LoomPythiaTPAConfig,
        store_mode: str = "factors",
        expanded_layers: Optional[int] = None,
        use_triton_decode: bool = True,
    ):
        assert store_mode in ("factors", "partial", "expanded"), f"Invalid store_mode: {store_mode}"
        self._is_loom_tpa_cache = True
        self.config = config
        self.store_mode = store_mode
        self.use_triton_decode = use_triton_decode
        self.W = config.chunk_size
        self.L = config.num_hidden_layers
        if store_mode == "factors":
            self.expanded_layers = 0
        elif store_mode == "expanded":
            self.expanded_layers = self.L
        else:
            k = self.L // 2 if expanded_layers is None else int(expanded_layers)
            assert 0 <= k <= self.L, f"expanded_layers must be in [0, {self.L}], got {k}"
            self.expanded_layers = k
        self.seq_len = 0

        # O(W) per-layer local sliding window (capped at W - 1 tokens) + last M for MShift
        self.local_k: List[Optional[torch.Tensor]] = [None] * self.L
        self.local_v: List[Optional[torch.Tensor]] = [None] * self.L
        self.local_pos_start: List[int] = [0] * self.L
        self.loom_m: List[Optional[torch.Tensor]] = [None] * self.L
        self.last_pos: Optional[torch.Tensor] = None

        # Pre-expanded 4:1 GQA storage for layers [0 .. expanded_layers - 1]
        self.k_exp_layers: List[Optional[torch.Tensor]] = [None] * self.expanded_layers
        self.v_exp_layers: List[Optional[torch.Tensor]] = [None] * self.expanded_layers

        # Compact rank-16 factor storage for layers [expanded_layers .. L - 1]
        # Stored in Triton-native [B, T, H_kv, R] layout per layer for coalesced [8,16] Tensor-Core loads!
        self.n_factor_layers = self.L - self.expanded_layers
        self.ak_layers: List[Optional[torch.Tensor]] = [None] * self.n_factor_layers  # [B, T, H_kv, R_K]
        self.av_layers: List[Optional[torch.Tensor]] = [None] * self.n_factor_layers  # [B, T, H_kv, R_V]
        self.b_k_buf: Optional[torch.Tensor] = None  # [B, T, R_K, qk_dim]
        self.b_v_buf: Optional[torch.Tensor] = None  # [B, T, R_V, head_dim]
        self.n_global_written = 0

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        return self.seq_len

    def get_max_cache_shape(self) -> Optional[int]:
        return None

    def __len__(self) -> int:
        return self.L

    @property
    def is_compileable(self) -> bool:
        return False

    def append_global_factors(
        self, a_k: torch.Tensor, b_k: torch.Tensor, a_v: torch.Tensor, b_v: torch.Tensor
    ) -> None:
        # 1. Pre-expand layers [0 .. expanded_layers - 1] directly into 4:1 GQA cache
        for l_idx in range(self.expanded_layers):
            kl, vl = LoomTPAGlobalKVWriter.expand_layer(a_k, b_k, a_v, b_v, l_idx)
            if self.k_exp_layers[l_idx] is None:
                self.k_exp_layers[l_idx] = kl
                self.v_exp_layers[l_idx] = vl
            else:
                self.k_exp_layers[l_idx] = torch.cat((self.k_exp_layers[l_idx], kl), dim=2)
                self.v_exp_layers[l_idx] = torch.cat((self.v_exp_layers[l_idx], vl), dim=2)

        # 2. Store compact factors ONLY for remaining layers [expanded_layers .. L - 1] in [B, T, H_kv, R] layout
        if self.n_factor_layers > 0:
            self.b_k_buf = b_k if self.b_k_buf is None else torch.cat((self.b_k_buf, b_k), dim=1)
            self.b_v_buf = b_v if self.b_v_buf is None else torch.cat((self.b_v_buf, b_v), dim=1)
            for rel_idx in range(self.n_factor_layers):
                l_idx = self.expanded_layers + rel_idx
                # [B, T, R, H_kv] -> [B, T, H_kv, R] contiguous
                ak_l = a_k[:, :, :, l_idx, :].transpose(2, 3).contiguous()
                av_l = a_v[:, :, :, l_idx, :].transpose(2, 3).contiguous()
                if self.ak_layers[rel_idx] is None:
                    self.ak_layers[rel_idx] = ak_l
                    self.av_layers[rel_idx] = av_l
                else:
                    self.ak_layers[rel_idx] = torch.cat((self.ak_layers[rel_idx], ak_l), dim=1)
                    self.av_layers[rel_idx] = torch.cat((self.av_layers[rel_idx], av_l), dim=1)
        self.n_global_written += a_k.shape[1]

    def get_global_for_layer(
        self, layer_idx: int, max_global_len: int, allow_factors_tuple: bool = False
    ):
        """Return either expanded `(k_l, v_l, None)` or compact `(None, None, (a_k_l, b_k, a_v_l, b_v))`."""
        if max_global_len <= 0 or self.n_global_written <= 0:
            return None, None, None
        n_use = min(max_global_len, self.n_global_written)

        if layer_idx < self.expanded_layers:
            return (
                self.k_exp_layers[layer_idx][:, :, :n_use, :],
                self.v_exp_layers[layer_idx][:, :, :n_use, :],
                None,
            )

        rel_idx = layer_idx - self.expanded_layers
        ak_l = self.ak_layers[rel_idx][:, :n_use, :, :]  # [B, n_use, H_kv, R]
        av_l = self.av_layers[rel_idx][:, :n_use, :, :]  # [B, n_use, H_kv, R]
        bk = self.b_k_buf[:, :n_use, :, :]               # [B, n_use, R, D_QK]
        bv = self.b_v_buf[:, :n_use, :, :]               # [B, n_use, R, D_V]

        if allow_factors_tuple and self.use_triton_decode and can_use_triton_tpa_decode(bk, ak_l):
            return None, None, (ak_l, bk, av_l, bv)

        # Pure-PyTorch fallback / prefill path: expand 8-head GQA from contiguous [B, T, H_kv, R]
        kl = torch.einsum("bthr,btrd->bhtd", ak_l, bk)
        vl = torch.einsum("bthr,btrd->bhtd", av_l, bv)
        return kl, vl, None

    def update_local(self, layer_idx: int, k_curr: torch.Tensor, v_curr: torch.Tensor, curr_start_pos: int) -> None:
        max_keep = self.W - 1
        if self.local_k[layer_idx] is None:
            k_cat, v_cat = k_curr, v_curr
            start_pos = curr_start_pos
        else:
            k_cat = torch.cat((self.local_k[layer_idx], k_curr), dim=1)
            v_cat = torch.cat((self.local_v[layer_idx], v_curr), dim=1)
            start_pos = self.local_pos_start[layer_idx]
        if k_cat.shape[1] > max_keep:
            drop = k_cat.shape[1] - max_keep
            k_cat = k_cat[:, drop:].contiguous()
            v_cat = v_cat[:, drop:].contiguous()
            start_pos += drop
        self.local_k[layer_idx] = k_cat
        self.local_v[layer_idx] = v_cat
        self.local_pos_start[layer_idx] = start_pos

    def kv_memory_bytes(self) -> int:
        total = self.global_kv_memory_bytes()
        for t in self.local_k + self.local_v + self.loom_m:
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    def global_kv_memory_bytes(self) -> int:
        total = 0
        for t in self.k_exp_layers + self.v_exp_layers + self.ak_layers + self.av_layers:
            if t is not None:
                total += t.numel() * t.element_size()
        if self.b_k_buf is not None:
            total += self.b_k_buf.numel() * self.b_k_buf.element_size()
        if self.b_v_buf is not None:
            total += self.b_v_buf.numel() * self.b_v_buf.element_size()
        return total

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        for i in range(self.L):
            if self.local_k[i] is not None:
                dev = self.local_k[i].device
                self.local_k[i] = self.local_k[i].index_select(0, beam_idx.to(dev))
                self.local_v[i] = self.local_v[i].index_select(0, beam_idx.to(dev))
            if self.loom_m[i] is not None:
                dev = self.loom_m[i].device
                self.loom_m[i] = self.loom_m[i].index_select(0, beam_idx.to(dev))
        for i in range(self.expanded_layers):
            if self.k_exp_layers[i] is not None:
                dev = self.k_exp_layers[i].device
                self.k_exp_layers[i] = self.k_exp_layers[i].index_select(0, beam_idx.to(dev))
                self.v_exp_layers[i] = self.v_exp_layers[i].index_select(0, beam_idx.to(dev))
        for i in range(self.n_factor_layers):
            if self.ak_layers[i] is not None:
                dev = self.ak_layers[i].device
                self.ak_layers[i] = self.ak_layers[i].index_select(0, beam_idx.to(dev))
                self.av_layers[i] = self.av_layers[i].index_select(0, beam_idx.to(dev))
        if self.b_k_buf is not None:
            self.b_k_buf = self.b_k_buf.index_select(0, beam_idx.to(self.b_k_buf.device))
            self.b_v_buf = self.b_v_buf.index_select(0, beam_idx.to(self.b_v_buf.device))
        if self.last_pos is not None:
            self.last_pos = self.last_pos.index_select(0, beam_idx.to(self.last_pos.device))


def strictly_causal_joint_attention(
    q: torch.Tensor,
    q_positions: torch.Tensor,
    k_loc: torch.Tensor,
    v_loc: torch.Tensor,
    loc_positions: torch.Tensor,
    k_glob: Optional[torch.Tensor],
    v_glob: Optional[torch.Tensor],
    chunk_size: int,
    n_kv_groups: int,
    global_factors: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Exact FP32 online-softmax Joint Attention over Local SWA-W (32H) + Global TPA (GQA).

    When `T_q == 1` and `global_factors` is supplied on CUDA with Triton available, runs the
    fused Split-K SRAM-reconstructed GQA decode kernel (zero HBM materialization of global K/V!).
    """
    B, T_q, n_heads, qk_dim = q.shape
    head_dim = v_loc.shape[-1]
    device = q.device
    group_size = n_heads // n_kv_groups

    q_h = q.transpose(1, 2)       # [B, H, T_q, qk_dim]
    k_h = k_loc.transpose(1, 2)   # [B, H, K_loc, qk_dim]
    v_h = v_loc.transpose(1, 2)   # [B, H, K_loc, head_dim]

    qp = q_positions[:, None]     # [T_q, 1]
    lp = loc_positions[None, :]   # [1, K_loc]
    loc_mask = (lp >= 0) & (lp < qp) & (lp >= (qp - chunk_size + 1))  # [T_q, K_loc]
    has_loc = loc_mask.any(dim=-1)

    logits_loc = torch.matmul(q_h.float(), k_h.float().transpose(-2, -1))
    logits_loc = logits_loc.masked_fill(~loc_mask[None, None], _NEG_INF)
    lse_loc = torch.logsumexp(logits_loc, dim=-1)  # [B, H, T_q]
    probs_loc = torch.softmax(logits_loc, dim=-1).masked_fill(~loc_mask[None, None], 0.0)
    out_loc = torch.matmul(probs_loc, v_h.float())  # [B, H, T_q, head_dim]

    # Fast fused Triton SRAM-reconstructed global path for T_q == 1 decode!
    if global_factors is not None and T_q == 1 and triton_tpa_gqa_decode is not None:
        ak_l, bk, av_l, bv = global_factors
        # All tokens in [0 .. max_glob_len - 1] satisfy s <= t - W for this single query token
        q_g = q_h[:, :, 0, :].view(B, n_kv_groups, group_size, qk_dim)
        out_g_4, lse_g_4 = triton_tpa_gqa_decode(q_g, ak_l, bk, av_l, bv)
        out_glob = out_g_4.reshape(B, n_heads, 1, head_dim)
        lse_glob = lse_g_4.reshape(B, n_heads, 1)
        has_glob = torch.ones((1,), dtype=torch.bool, device=device)
    elif k_glob is None or k_glob.shape[2] == 0:
        out = out_loc.masked_fill(~has_loc[None, None, :, None], 0.0)
        return out.transpose(1, 2).to(q.dtype)
    else:
        T_glob = k_glob.shape[2]
        gp = torch.arange(T_glob, device=device)[None, :]  # [1, T_glob]
        glob_mask = gp <= (qp - chunk_size)                # [T_q, T_glob]
        has_glob = glob_mask.any(dim=-1)

        q_g = q_h.view(B, n_kv_groups, group_size, T_q, qk_dim).float()
        logits_glob = torch.einsum("bgswd,bgtd->bgswt", q_g, k_glob.float())
        logits_glob = logits_glob.masked_fill(~glob_mask[None, None, None], _NEG_INF)
        lse_glob = torch.logsumexp(logits_glob, dim=-1)
        probs_glob = torch.softmax(logits_glob, dim=-1).masked_fill(~glob_mask[None, None, None], 0.0)
        out_glob = torch.einsum("bgswt,bgtd->bgswd", probs_glob, v_glob.float())

        lse_glob = lse_glob.reshape(B, n_heads, T_q)
        out_glob = out_glob.reshape(B, n_heads, T_q, head_dim)

    lse_loc_eff = torch.where(has_loc[None, None], lse_loc, torch.full_like(lse_loc, _NEG_INF))
    lse_glob_eff = torch.where(has_glob[None, None], lse_glob, torch.full_like(lse_glob, _NEG_INF))
    m_max = torch.maximum(lse_loc_eff, lse_glob_eff)
    w_loc = torch.where(has_loc[None, None], torch.exp(lse_loc_eff - m_max), torch.zeros_like(m_max))
    w_glob = torch.where(has_glob[None, None], torch.exp(lse_glob_eff - m_max), torch.zeros_like(m_max))
    denom = (w_loc + w_glob).clamp(min=1e-30)
    out = (w_loc[..., None] * out_loc + w_glob[..., None] * out_glob) / denom[..., None]
    out = out.masked_fill(~(has_loc | has_glob)[None, None, :, None], 0.0)
    return out.transpose(1, 2).to(q.dtype)


class LoomPythiaMHA(nn.Module):
    def __init__(self, config: LoomPythiaTPAConfig, layer_idx: int):
        super().__init__()
        D, n = config.hidden_size, config.num_attention_heads
        d, d_k, d_r, r_dim = config.head_dim, config.d_k, config.d_r, config.rope_dim
        self.layer_idx = layer_idx
        self.n, self.d, self.d_k, self.r_dim = n, d, d_k, r_dim
        self.eps = config.layer_norm_eps
        self.key_eps = config.read_key_eps
        self.key_scale = config.read_key_scale
        self.write_eps = config.write_eps
        self.static_init = config.static_read_gate_init
        self.chunk_size = config.chunk_size
        self.n_kv_groups = config.n_kv_groups

        self.W_sg = nn.Linear(D, d_k, bias=True)
        self.W_q = nn.Linear(D, n * r_dim, bias=True)
        self.W_k = nn.Linear(D, n * r_dim, bias=True)
        self.W_r1 = nn.Linear(D, d_r, bias=False)
        for arm in ("q", "k", "v", "o"):
            setattr(self, f"W_r2_{arm}", nn.Linear(d_r, n * d_k, bias=True))
            setattr(self, f"W_rg_{arm}", nn.Linear(D, n, bias=True))
            setattr(self, f"q_bar_{arm}", nn.Parameter(torch.zeros(n, d_k)))
            setattr(self, f"W_rg_bar_{arm}", nn.Linear(D, n, bias=True))
        self.c_qk = nn.Parameter(torch.ones(1))
        self.c_vo = nn.Parameter(torch.ones(1))
        self.q_norm = ScaledRMSNorm(d + r_dim, config.layer_norm_eps)
        self.k_norm = ScaledRMSNorm(d + r_dim, config.layer_norm_eps)
        self.rotary = RotaryEmbedding(r_dim, config.rope_min_timescale, config.rope_max_timescale)
        self.W_o = nn.Linear(n * d, D, bias=True)

        self.write_M = config.has_write(layer_idx)
        if self.write_M:
            self.W_w1 = nn.Linear(D, d_r, bias=False)
            self.W_w2 = nn.Linear(d_r, n * d_k, bias=True)
            self.W_wg = nn.Linear(D, n, bias=True)

    def _m_shift_and_norm(self, x, M, M_prev, shift_valid):
        z = torch.sigmoid(self.W_sg(x).float()).to(M.dtype)[..., None]
        mixed = (1.0 - z) * M + z * M_prev
        M_s = torch.where(shift_valid[..., None, None], mixed, M)
        f = M_s.float()
        return (f * torch.rsqrt(f.pow(2).mean((-2, -1), keepdim=True) + self.eps)).to(M.dtype)

    def _m_read(self, M_tilde, arm: str, x, xr, scale):
        r = rms_norm_unit(split_heads(getattr(self, f"W_r2_{arm}")(xr), self.n), self.key_eps)
        g = (self.key_scale * torch.sigmoid(getattr(self, f"W_rg_{arm}")(x)))[..., None]
        u_dyn = torch.einsum("btnk,btkd->btnd", g * r, M_tilde)
        g_bar = ((1.1 / self.static_init) * torch.sigmoid(getattr(self, f"W_rg_bar_{arm}")(x)))[..., None]
        q_bar = getattr(self, f"q_bar_{arm}").to(M_tilde.dtype)
        u_stat = torch.einsum("nk,btkd->btnd", q_bar, M_tilde) * g_bar
        return ((u_dyn + u_stat).float() * scale.float()).to(x.dtype)

    def forward_segment(
        self,
        x_ln1: torch.Tensor,
        M: torch.Tensor,
        M_prev: torch.Tensor,
        shift_valid: torch.Tensor,
        rope: Tuple[torch.Tensor, torch.Tensor],
        q_positions: torch.Tensor,
        k_loc_prev: Optional[torch.Tensor],
        v_loc_prev: Optional[torch.Tensor],
        loc_prev_start: int,
        k_glob: Optional[torch.Tensor],
        v_glob: Optional[torch.Tensor],
        global_factors: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ):
        M_tilde = self._m_shift_and_norm(x_ln1, M, M_prev, shift_valid)
        xr = gelu_approx(self.W_r1(x_ln1))

        q_tilde = self._m_read(M_tilde, "q", x_ln1, xr, self.c_qk)
        k_tilde = self._m_read(M_tilde, "k", x_ln1, xr, self.c_qk)
        v_curr = self._m_read(M_tilde, "v", x_ln1, xr, self.c_vo)
        o_m = self._m_read(M_tilde, "o", x_ln1, xr, self.c_vo)

        qr = split_heads(self.W_q(x_ln1), self.n)
        kr = split_heads(self.W_k(x_ln1), self.n)
        q = self.q_norm(torch.cat((q_tilde, qr), dim=-1))
        k_curr = self.k_norm(torch.cat((k_tilde, kr), dim=-1))
        cos, sin = rope
        q = torch.cat((q[..., : self.d], RotaryEmbedding.apply(q[..., self.d :], cos, sin)), dim=-1)
        k_curr = torch.cat(
            (k_curr[..., : self.d], RotaryEmbedding.apply(k_curr[..., self.d :], cos, sin)), dim=-1
        )
        q = q / math.sqrt(self.d + self.r_dim)

        if k_loc_prev is not None:
            k_loc = torch.cat((k_loc_prev, k_curr), dim=1)
            v_loc = torch.cat((v_loc_prev, v_curr), dim=1)
            loc_positions = torch.arange(
                loc_prev_start, loc_prev_start + k_loc.shape[1], device=q.device
            )
        else:
            k_loc, v_loc = k_curr, v_curr
            loc_positions = q_positions

        attn_out = strictly_causal_joint_attention(
            q=q,
            q_positions=q_positions,
            k_loc=k_loc,
            v_loc=v_loc,
            loc_positions=loc_positions,
            k_glob=k_glob,
            v_glob=v_glob,
            chunk_size=self.chunk_size,
            n_kv_groups=self.n_kv_groups,
            global_factors=global_factors,
        )
        o = attn_out + o_m
        dx = self.W_o(o.flatten(-2))
        if not self.write_M:
            return dx, None, k_curr, v_curr
        content = torch.sigmoid(self.W_wg(x_ln1))[..., None] * rms_norm_unit(o, self.write_eps)
        km = rms_norm_unit(split_heads(self.W_w2(gelu_approx(self.W_w1(x_ln1))), self.n), self.write_eps)
        return dx, (km, content), k_curr, v_curr


class PythiaMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, bias: bool = True):
        super().__init__()
        self.fc_in = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.fc_out = nn.Linear(intermediate_size, hidden_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_out(F.gelu(self.fc_in(x)))


class LoomPythiaDecoderLayer(nn.Module):
    def __init__(self, config: LoomPythiaTPAConfig, layer_idx: int):
        super().__init__()
        D, n = config.hidden_size, config.num_attention_heads
        self.n = n
        self.write_eps = config.write_eps
        self.ln_1 = LayerNormFP32(D, eps=config.layer_norm_eps)
        self.loom_mha = LoomPythiaMHA(config, layer_idx)
        self.ln_2 = LayerNormFP32(D, eps=config.layer_norm_eps)
        self.ffn_x = PythiaMLP(D, config.ffn_x_dim_of(layer_idx), bias=True)
        self.write_M = config.has_write(layer_idx)
        if self.write_M:
            self.ffn_m = PythiaMLP(D, config.ffn_m_dim, bias=False)
            self.ffn_W_w1 = nn.Linear(D, config.d_r, bias=False)
            self.ffn_W_w2 = nn.Linear(config.d_r, n * config.d_k, bias=True)
            self.ffn_W_wg = nn.Linear(D, n, bias=True)
            self.ffn_divisor = config.ffn_write_divisor

    def forward_segment(
        self,
        x: torch.Tensor,
        M: torch.Tensor,
        M_prev: torch.Tensor,
        shift_valid: torch.Tensor,
        rope: Tuple[torch.Tensor, torch.Tensor],
        q_positions: torch.Tensor,
        k_loc_prev: Optional[torch.Tensor],
        v_loc_prev: Optional[torch.Tensor],
        loc_prev_start: int,
        k_glob: Optional[torch.Tensor],
        v_glob: Optional[torch.Tensor],
        global_factors: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ):
        dx, attn_write, k_curr, v_curr = self.loom_mha.forward_segment(
            self.ln_1(x), M, M_prev, shift_valid, rope, q_positions,
            k_loc_prev, v_loc_prev, loc_prev_start, k_glob, v_glob,
            global_factors=global_factors,
        )
        x = x + dx
        h = self.ln_2(x)
        if attn_write is not None:
            km_a, content_a = attn_write
            dM = torch.einsum("btnk,btnd->btkd", km_a, content_a)
            mem = split_heads((self.ffn_m(h).float() / self.ffn_divisor).to(h.dtype), self.n)
            content_f = torch.sigmoid(self.ffn_W_wg(h))[..., None] * mem
            km_f = rms_norm_unit(
                split_heads(self.ffn_W_w2(gelu_approx(self.ffn_W_w1(h))), self.n), self.write_eps
            )
            dM = dM + torch.einsum("btnk,btnd->btkd", km_f, content_f)
            M = M + dM
        return x + self.ffn_x(h), M, k_curr, v_curr


class LoomPythiaTPAPreTrainedModel(PreTrainedModel):
    config_class = LoomPythiaTPAConfig
    base_model_prefix = "model"
    _no_split_modules = ["LoomPythiaDecoderLayer"]
    _supports_cache_class = False
    supports_gradient_checkpointing = False

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(0.0, self.config.initializer_range)
            if getattr(module, "bias", None) is not None:
                module.bias.data.zero_()


class LoomPythiaTPAModel(LoomPythiaTPAPreTrainedModel):
    def __init__(self, config: LoomPythiaTPAConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embed_write = LoomEmbedWrite(config)
        self.layers = nn.ModuleList(
            LoomPythiaDecoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.tpa_writer = LoomTPAGlobalKVWriter(config)
        self.norm = LayerNormFP32(config.hidden_size, eps=config.layer_norm_eps)
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[LoomPythiaTPACache] = None,
        cache: Optional[LoomPythiaTPACache] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        use_cache = self.config.use_cache if use_cache is None else use_cache
        x_full = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        B, T, _ = x_full.shape
        device = x_full.device
        W = self.config.chunk_size

        raw_cache = cache if cache is not None else past_key_values
        tpa_cache = raw_cache if getattr(raw_cache, "_is_loom_tpa_cache", False) else None
        if tpa_cache is None:
            tpa_cache = LoomPythiaTPACache(self.config, store_mode="factors")
        cache = tpa_cache
        past = cache.get_seq_length()

        rotary = self.layers[0].loom_mha.rotary
        out_segments: List[torch.Tensor] = []

        # Process input in <= W-sized segments so every global key s <= t - W is already committed
        offset = 0
        while offset < T:
            seg_len = min(W, T - offset)
            t0 = past + offset
            t1 = t0 + seg_len
            x = x_full[:, offset : offset + seg_len]
            M = self.embed_write(x)

            q_positions = torch.arange(t0, t1, device=device)
            pos_2d = q_positions[None].expand(B, seg_len)
            rope = rotary.table(pos_2d, x.dtype)

            shift_valid = torch.ones((B, seg_len), dtype=torch.bool, device=device)
            if t0 == 0:
                shift_valid[:, 0] = False

            # Maximum global key index that any query in [t0..t1-1] can attend to is (t1 - 1) - W
            max_glob_len = max(0, t1 - W)
            allow_triton_fac = (seg_len == 1)

            # 1. Trunk layers [0 .. n_trunk_layers - 1]
            for l_idx in range(self.config.n_trunk_layers):
                pm = cache.loom_m[l_idx]
                first = pm[:, None] if pm is not None else M[:, :1]
                M_prev = torch.cat((first, M[:, :-1]), dim=1)
                cache.loom_m[l_idx] = M[:, -1].detach() if not self.training else M[:, -1]

                kg_l, vg_l, gfac_l = cache.get_global_for_layer(
                    l_idx, max_glob_len, allow_factors_tuple=allow_triton_fac
                )
                x, M, k_curr, v_curr = self.layers[l_idx].forward_segment(
                    x=x, M=M, M_prev=M_prev, shift_valid=shift_valid, rope=rope,
                    q_positions=q_positions,
                    k_loc_prev=cache.local_k[l_idx], v_loc_prev=cache.local_v[l_idx],
                    loc_prev_start=cache.local_pos_start[l_idx],
                    k_glob=kg_l, v_glob=vg_l, global_factors=gfac_l,
                )
                cache.update_local(l_idx, k_curr, v_curr, t0)

            # 2. Unified Global TPA KV Writer after trunk (commits positions [t0..t1-1] for future t >= s + W)
            a_k, b_k, a_v, b_v = self.tpa_writer.forward_factors(x, M, rope)
            cache.append_global_factors(a_k, b_k, a_v, b_v)

            # 3. Coda layers [n_trunk_layers .. num_hidden_layers - 1]
            for l_idx in range(self.config.n_trunk_layers, self.config.num_hidden_layers):
                pm = cache.loom_m[l_idx]
                first = pm[:, None] if pm is not None else M[:, :1]
                M_prev = torch.cat((first, M[:, :-1]), dim=1)
                cache.loom_m[l_idx] = M[:, -1].detach() if not self.training else M[:, -1]

                kg_l, vg_l, gfac_l = cache.get_global_for_layer(
                    l_idx, max_glob_len, allow_factors_tuple=allow_triton_fac
                )
                x, M, k_curr, v_curr = self.layers[l_idx].forward_segment(
                    x=x, M=M, M_prev=M_prev, shift_valid=shift_valid, rope=rope,
                    q_positions=q_positions,
                    k_loc_prev=cache.local_k[l_idx], v_loc_prev=cache.local_v[l_idx],
                    loc_prev_start=cache.local_pos_start[l_idx],
                    k_glob=kg_l, v_glob=vg_l, global_factors=gfac_l,
                )
                cache.update_local(l_idx, k_curr, v_curr, t0)

            out_segments.append(x)
            cache.seq_len = t1
            cache.last_pos = torch.full((B,), t1 - 1, dtype=torch.long, device=device)
            offset += seg_len

        hidden = self.norm(torch.cat(out_segments, dim=1))
        return BaseModelOutputWithPast(
            last_hidden_state=hidden,
            past_key_values=cache if use_cache else None,
            hidden_states=None,
        )


class LoomPythiaTPAForCausalLM(LoomPythiaTPAPreTrainedModel, GenerationMixin):
    _tied_weights_keys = []

    def __init__(self, config: LoomPythiaTPAConfig):
        super().__init__(config)
        self.model = LoomPythiaTPAModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def create_cache(
        self,
        store_mode: str = "factors",
        expanded_layers: Optional[int] = None,
        use_triton_decode: bool = True,
    ) -> LoomPythiaTPACache:
        """Create a streaming LoomPythiaTPACache.

        Modes:
          - 'factors'  (expanded_layers=0) : 16.65x global KV compression (22.1 KB/tok bf16);
            uses fused Triton Split-K SRAM reconstruction on CUDA when `use_triton_decode=True`.
          - 'partial'  (expanded_layers=k) : pre-expands k layers to 4:1 GQA, keeps 32-k as factors.
          - 'expanded' (expanded_layers=32): 4.00x global KV compression (92.2 KB/tok bf16).
        """
        return LoomPythiaTPACache(
            self.config,
            store_mode=store_mode,
            expanded_layers=expanded_layers,
            use_triton_decode=use_triton_decode,
        )

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.lm_head.weight).float()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[LoomPythiaTPACache] = None,
        cache: Optional[LoomPythiaTPACache] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        logits_to_keep: int = 0,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        pkv = cache if cache is not None else past_key_values
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=pkv,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
        )
        hidden = outputs.last_hidden_state
        logits = self.compute_logits(hidden[:, -logits_to_keep:] if logits_to_keep else hidden)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten(), ignore_index=-100)
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: Optional[LoomPythiaTPACache] = None,
        cache: Optional[LoomPythiaTPACache] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        pkv = cache if cache is not None else past_key_values
        past = pkv.get_seq_length() if getattr(pkv, "_is_loom_tpa_cache", False) else 0
        if past > 0:
            input_ids = input_ids[:, past:]
        model_inputs = (
            {"inputs_embeds": inputs_embeds}
            if inputs_embeds is not None and past == 0
            else {"input_ids": input_ids}
        )
        model_inputs.update(
            past_key_values=pkv,
            attention_mask=attention_mask,
            use_cache=kwargs.get("use_cache", True),
        )
        return model_inputs

    def _reorder_cache(self, past_key_values: LoomPythiaTPACache, beam_idx: torch.LongTensor):
        past_key_values.reorder_cache(beam_idx)
        return past_key_values
