"""Block-Recurrent Unified TPA-KV Model Surgery for Caiyun-AI/LoomPythia-2.8B.

Implements:
  1. Lossless per-layer head permutation (`permute_loompythia_heads`) so arbitrary
     similarity-clustered 8x4 head partitions become contiguous 4:1 GQA groups.
  2. `LoomTPAGlobalKVWriter`: reads shared B_K_sem [R, 80] and B_V [R, 80] directly
     from post-trunk matrix memory M_trunk [64, 80] (zero rotation!), projects
     B_K_rot [R, 20] from x_trunk with RoPE, and generates cross-layer, cross-group
     mixing weights A_K, A_V [R, 32, 8].
  3. `BlockRecurrentTPALoomPythia`: exact Chunk-W (W=128) strictly-causal Joint-Softmax
     attention (Local SWA-128 32-head MHA + Global Recurrent TPA 4:1 GQA for s <= t-W),
     preserving exact MShift boundary handoff, step-0 local parity, and full BPTT via
     per-chunk gradient checkpointing.
  4. Lightweight LoRA injection on attention/port projections for Stage-2 post-training.
"""

from __future__ import annotations

from contextlib import contextmanager
import functools
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

_NEG_INF = -1e30


def rms_norm_unit(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    f = x.float()
    return (f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def rms_norm_matrix(M: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    f = M.float()
    return (f * torch.rsqrt(f.pow(2).mean((-2, -1), keepdim=True) + eps)).to(M.dtype)


def apply_half_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


@torch.no_grad()
def permute_layer_heads(layer: nn.Module, perm: torch.Tensor) -> None:
    """Losslessly permute the `n` attention heads of a LoomPythiaDecoderLayer in-place.

    `perm` is a 1D LongTensor of length `n` where new head `i` takes old head `perm[i]`.
    Local attention outputs, W_o(o), and dM = sum_h k_h (x) o_h are invariant.
    """
    mha = layer.loom_mha
    n, d, d_k, r_dim = mha.n, mha.d, mha.d_k, mha.r_dim
    perm = perm.to(device=mha.W_q.weight.device, dtype=torch.long)
    assert perm.shape == (n,) and torch.equal(perm.sort().values, torch.arange(n, device=perm.device))

    def _perm_out(lin: nn.Linear, per_head_dim: int):
        w = lin.weight.data.view(n, per_head_dim, -1)[perm].reshape_as(lin.weight.data)
        lin.weight.data.copy_(w)
        if lin.bias is not None:
            b = lin.bias.data.view(n, per_head_dim)[perm].reshape_as(lin.bias.data)
            lin.bias.data.copy_(b)

    _perm_out(mha.W_q, r_dim)
    _perm_out(mha.W_k, r_dim)
    for arm in ("q", "k", "v", "o"):
        _perm_out(getattr(mha, f"W_r2_{arm}"), d_k)
        _perm_out(getattr(mha, f"W_rg_{arm}"), 1)
        _perm_out(getattr(mha, f"W_rg_bar_{arm}"), 1)
        q_bar = getattr(mha, f"q_bar_{arm}")
        q_bar.data.copy_(q_bar.data[perm])

    # W_o: input columns are [n, d], bias [D] is invariant
    wo = mha.W_o.weight.data.view(-1, n, d)[:, perm, :].reshape_as(mha.W_o.weight.data)
    mha.W_o.weight.data.copy_(wo)

    if mha.write_M:
        _perm_out(mha.W_w2, d_k)
        _perm_out(mha.W_wg, 1)


@torch.no_grad()
def permute_loompythia_heads(model: nn.Module, perms: torch.Tensor) -> None:
    """Apply per-layer head permutations `perms [L, n]` across all layers in-place."""
    for l_idx, layer in enumerate(model.model.layers):
        permute_layer_heads(layer, perms[l_idx])


def strictly_causal_joint_chunk_attention(
    q: torch.Tensor,
    k_loc_prev: Optional[torch.Tensor],
    v_loc_prev: Optional[torch.Tensor],
    k_loc_curr: torch.Tensor,
    v_loc_curr: torch.Tensor,
    k_glob_past: Optional[torch.Tensor],
    v_glob_past: Optional[torch.Tensor],
    chunk_idx: int,
    chunk_size: int,
    n_kv_groups: int,
) -> torch.Tensor:
    """Exact FP32 online-softmax merge of strictly-causal Local SWA-W (32H) + Global TPA (GQA).

    Note: `q` is ALREADY scaled by 1/sqrt(d + r_dim) (LoomPythia convention).
    Args:
      q: [B, W, n_heads, qk_dim]
      k_loc_prev, k_loc_curr: [B, W, n_heads, qk_dim]
      v_loc_prev, v_loc_curr: [B, W, n_heads, head_dim]
      k_glob_past: [B, n_kv_groups, T_past, qk_dim] or None (when chunk_idx == 0 or SWA-only)
      v_glob_past: [B, n_kv_groups, T_past, head_dim] or None
    Returns:
      attn_out: [B, W, n_heads, head_dim] in q.dtype (zero at t=0 where no keys are valid).
    """
    B, W, n_heads, qk_dim = q.shape
    head_dim = v_loc_curr.shape[-1]
    device = q.device
    group_size = n_heads // n_kv_groups

    # 1. Local SWA-W branch: strictly causal (t - W < s < t)
    q_h = q.transpose(1, 2)  # [B, n_heads, W, qk_dim]
    if k_loc_prev is not None:
        k_loc = torch.cat((k_loc_prev, k_loc_curr), dim=1).transpose(1, 2)  # [B, n_heads, 2W, qk_dim]
        v_loc = torch.cat((v_loc_prev, v_loc_curr), dim=1).transpose(1, 2)
        loc_pos = (chunk_idx - 1) * chunk_size + torch.arange(2 * W, device=device)[None, :]
    else:
        k_loc = k_loc_curr.transpose(1, 2)  # [B, n_heads, W, qk_dim]
        v_loc = v_loc_curr.transpose(1, 2)
        loc_pos = chunk_idx * chunk_size + torch.arange(W, device=device)[None, :]

    q_pos = chunk_idx * chunk_size + torch.arange(W, device=device)[:, None]
    loc_mask = (loc_pos >= 0) & (loc_pos < q_pos) & (loc_pos >= (q_pos - chunk_size + 1))  # [W, K_loc]
    has_loc = loc_mask.any(dim=-1)  # [W]

    logits_loc = torch.matmul(q_h.float(), k_loc.float().transpose(-2, -1))  # [B, n_heads, W, K_loc]
    logits_loc = logits_loc.masked_fill(~loc_mask[None, None, :, :], _NEG_INF)
    lse_loc = torch.logsumexp(logits_loc, dim=-1)  # [B, n_heads, W]
    probs_loc = torch.softmax(logits_loc, dim=-1)
    probs_loc = probs_loc.masked_fill(~loc_mask[None, None, :, :], 0.0)
    out_loc = torch.matmul(probs_loc, v_loc.float())  # [B, n_heads, W, head_dim]

    if k_glob_past is None or k_glob_past.shape[2] == 0:
        out = out_loc.masked_fill(~has_loc[None, None, :, None], 0.0)
        return out.transpose(1, 2).to(q.dtype)

    # 2. Global TPA branch: s <= t - W (4:1 GQA)
    T_past = k_glob_past.shape[2]
    glob_pos = torch.arange(T_past, device=device)[None, :]  # [1, T_past]
    glob_mask = glob_pos <= (q_pos - chunk_size)  # [W, T_past]
    has_glob = glob_mask.any(dim=-1)  # [W]

    # Reshape Q to [B, n_kv_groups, group_size, W, qk_dim]
    q_g = q_h.view(B, n_kv_groups, group_size, W, qk_dim).float()
    logits_glob = torch.einsum("bgswd,bgtd->bgswt", q_g, k_glob_past.float())  # [B, G, g, W, T_past]
    logits_glob = logits_glob.masked_fill(~glob_mask[None, None, None, :, :], _NEG_INF)
    lse_glob = torch.logsumexp(logits_glob, dim=-1)  # [B, G, g, W]
    probs_glob = torch.softmax(logits_glob, dim=-1)
    probs_glob = probs_glob.masked_fill(~glob_mask[None, None, None, :, :], 0.0)
    out_glob = torch.einsum("bgswt,bgtd->bgswd", probs_glob, v_glob_past.float())

    lse_glob = lse_glob.reshape(B, n_heads, W)
    out_glob = out_glob.reshape(B, n_heads, W, head_dim)

    # 3. Exact FP32 online softmax merge
    lse_loc_eff = torch.where(has_loc[None, None, :], lse_loc, torch.full_like(lse_loc, _NEG_INF))
    lse_glob_eff = torch.where(has_glob[None, None, :], lse_glob, torch.full_like(lse_glob, _NEG_INF))
    m_max = torch.maximum(lse_loc_eff, lse_glob_eff)
    w_loc = torch.where(has_loc[None, None, :], torch.exp(lse_loc_eff - m_max), torch.zeros_like(m_max))
    w_glob = torch.where(has_glob[None, None, :], torch.exp(lse_glob_eff - m_max), torch.zeros_like(m_max))
    denom = (w_loc + w_glob).clamp(min=1e-30)
    out = (w_loc[..., None] * out_loc + w_glob[..., None] * out_glob) / denom[..., None]
    any_valid = has_loc | has_glob
    out = out.masked_fill(~any_valid[None, None, :, None], 0.0)
    return out.transpose(1, 2).to(q.dtype)


class LoomTPAGlobalKVWriter(nn.Module):
    """Unified Global TPA KV Writer tailored to LoomPythia's dual-stream (x, M).

    Reads B_K_sem [R_K, d] and B_V [R_V, d] directly from post-trunk M [d_k, d]
    without any rotation on the d=80 semantic coordinates; projects B_K_rot [R_K, r_dim]
    from x_trunk and applies RoPE after factor-level RMSNorm.
    """

    def __init__(
        self,
        hidden_size: int = 2560,
        num_layers: int = 32,
        n_kv_groups: int = 8,
        head_dim: int = 80,
        rope_dim: int = 20,
        d_k: int = 64,
        d_r: int = 640,
        rank_k: int = 16,
        rank_v: int = 16,
        eps: float = 1e-5,
        key_eps: float = 1e-4,
        key_scale: float = 0.1,
        static_init: float = 0.99,
    ):
        super().__init__()
        self.D = hidden_size
        self.L = num_layers
        self.H_kv = n_kv_groups
        self.d = head_dim
        self.r_dim = rope_dim
        self.qk_dim = head_dim + rope_dim
        self.d_k = d_k
        self.R_K = rank_k
        self.R_V = rank_v
        self.eps = eps
        self.key_eps = key_eps
        self.key_scale = key_scale
        self.static_init = static_init

        # Shared control bottleneck for MRead ports (B_K_sem + B_V)
        self.W_r1 = nn.Linear(hidden_size, d_r, bias=False)
        self.W_r2_bk = nn.Linear(d_r, rank_k * d_k, bias=True)
        self.W_rg_bk = nn.Linear(hidden_size, rank_k, bias=True)
        self.q_bar_bk = nn.Parameter(torch.randn(rank_k, d_k) * (1.0 / math.sqrt(d_k)))
        self.W_rg_bar_bk = nn.Linear(hidden_size, rank_k, bias=True)

        self.W_r2_bv = nn.Linear(d_r, rank_v * d_k, bias=True)
        self.W_rg_bv = nn.Linear(hidden_size, rank_v, bias=True)
        self.q_bar_bv = nn.Parameter(torch.randn(rank_v, d_k) * (1.0 / math.sqrt(d_k)))
        self.W_rg_bar_bv = nn.Linear(hidden_size, rank_v, bias=True)

        # RoPE slice of B_K from control stream x_trunk
        self.W_bk_rot = nn.Linear(hidden_size, rank_k * rope_dim, bias=True)
        self.bk_norm_weight = nn.Parameter(torch.ones(self.qk_dim))

        # Cross-layer, cross-group mixing factors A_K, A_V
        h_glob = num_layers * n_kv_groups
        self.W_ak = nn.Linear(hidden_size, rank_k * h_glob, bias=True)
        self.W_av = nn.Linear(hidden_size, rank_v * h_glob, bias=True)
        self.ak_head_gain = nn.Parameter(torch.ones(num_layers, n_kv_groups))
        self.av_head_gain = nn.Parameter(torch.ones(num_layers, n_kv_groups))

        self._init_parameters()

    def _init_parameters(self):
        # Smooth Loom-style initialization: modest dynamic gates, clean static basis
        nn.init.normal_(self.W_r1.weight, std=0.02)
        for lin in (self.W_r2_bk, self.W_r2_bv, self.W_bk_rot):
            nn.init.normal_(lin.weight, std=0.02)
            nn.init.zeros_(lin.bias)
        for lin in (self.W_rg_bk, self.W_rg_bv):
            nn.init.zeros_(lin.weight)
            nn.init.constant_(lin.bias, -2.0)
        for lin in (self.W_rg_bar_bk, self.W_rg_bar_bv):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        for lin in (self.W_ak, self.W_av):
            nn.init.normal_(lin.weight, std=0.01)
            nn.init.normal_(lin.bias, std=0.02)

    def _mread_basis(
        self,
        M_n: torch.Tensor,
        x_n: torch.Tensor,
        xr: torch.Tensor,
        W_r2: nn.Linear,
        W_rg: nn.Linear,
        q_bar: nn.Parameter,
        W_rg_bar: nn.Linear,
        rank: int,
    ) -> torch.Tensor:
        r = rms_norm_unit(W_r2(xr).unflatten(-1, (rank, self.d_k)), self.key_eps)
        g = (self.key_scale * torch.sigmoid(W_rg(x_n)))[..., None]
        u_dyn = torch.einsum("btrk,btkd->btrd", g * r, M_n)
        g_bar = ((1.1 / self.static_init) * torch.sigmoid(W_rg_bar(x_n)))[..., None]
        u_stat = torch.einsum("rk,btkd->btrd", q_bar.to(M_n.dtype), M_n) * g_bar
        return (u_dyn + u_stat).to(x_n.dtype)

    def forward_factors(
        self,
        x_trunk: torch.Tensor,
        M_trunk: torch.Tensor,
        rope: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute compact TPA factors (a_k, b_k, a_v, b_v).

        Returns:
          a_k: [B, W, R_K, L, H_kv]
          b_k: [B, W, R_K, 100] (RMSNormed + RoPE on last 20 dims)
          a_v: [B, W, R_V, L, H_kv]
          b_v: [B, W, R_V, 80] (directly from M_trunk, unrotated!)
        """
        B, W, _ = x_trunk.shape
        x_n = rms_norm_unit(x_trunk, self.eps)
        M_n = rms_norm_matrix(M_trunk, self.eps)
        xr = F.gelu(self.W_r1(x_n), approximate="tanh")

        b_k_sem = self._mread_basis(
            M_n, x_n, xr, self.W_r2_bk, self.W_rg_bk, self.q_bar_bk, self.W_rg_bar_bk, self.R_K
        )
        b_v = self._mread_basis(
            M_n, x_n, xr, self.W_r2_bv, self.W_rg_bv, self.q_bar_bv, self.W_rg_bar_bv, self.R_V
        )
        b_k_rot = self.W_bk_rot(x_n).view(B, W, self.R_K, self.r_dim)

        b_k_pre = torch.cat((b_k_sem, b_k_rot), dim=-1)  # [B, W, R_K, 100]
        b_k_norm = rms_norm_unit(b_k_pre, self.eps) * self.bk_norm_weight.to(b_k_pre.dtype)
        cos, sin = rope  # [B, W, 1, r_dim//2]
        b_k = torch.cat(
            (b_k_norm[..., : self.d], apply_half_rope(b_k_norm[..., self.d :], cos, sin)),
            dim=-1,
        )

        a_k_raw = self.W_ak(x_n).view(B, W, self.R_K, self.L, self.H_kv).float()
        a_k_l2 = a_k_raw * torch.rsqrt(a_k_raw.pow(2).sum(dim=2, keepdim=True) + self.eps)
        a_k = (a_k_l2 * self.ak_head_gain[None, None, None, :, :].float()).to(x_trunk.dtype)

        a_v_raw = self.W_av(x_n).view(B, W, self.R_V, self.L, self.H_kv).float()
        a_v = (
            a_v_raw / math.sqrt(self.R_V) * self.av_head_gain[None, None, None, :, :].float()
        ).to(x_trunk.dtype)
        return a_k, b_k, a_v, b_v

    @staticmethod
    def expand_factors(
        a_k: torch.Tensor,
        b_k: torch.Tensor,
        a_v: torch.Tensor,
        b_v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Materialize global KV chunk: [B, L, H_kv, W, qk_dim] and [B, L, H_kv, W, head_dim]."""
        k_glob = torch.einsum("bwrgh,bwrd->bghwd", a_k, b_k)
        v_glob = torch.einsum("bwrgh,bwrd->bghwd", a_v, b_v)
        return k_glob, v_glob

    def forward(
        self,
        x_trunk: torch.Tensor,
        M_trunk: torch.Tensor,
        rope: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        a_k, b_k, a_v, b_v = self.forward_factors(x_trunk, M_trunk, rope)
        return self.expand_factors(a_k, b_k, a_v, b_v)


class LoRALinear(nn.Module):
    """Drop-in zero-init LoRA wrapper around an existing nn.Linear."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scale = alpha / rank
        self.enabled = True
        dtype = base.weight.dtype
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        a = self.lora_A.to(x.dtype)
        b = self.lora_B.to(x.dtype)
        delta = F.linear(F.linear(x, a), b) * self.scale
        return out + delta


@contextmanager
def disable_lora(model: nn.Module):
    """Temporarily disable all LoRALinear adapters so `model` acts as exact frozen teacher."""
    modules = [m for m in model.modules() if isinstance(m, LoRALinear)]
    prev = [m.enabled for m in modules]
    try:
        for m in modules:
            m.enabled = False
        yield
    finally:
        for m, st in zip(modules, prev):
            m.enabled = st


def inject_lora_on_attention(model: nn.Module, rank: int = 16, alpha: float = 32.0) -> int:
    """Attach LoRA adapters to attention/port projections across all LoomPythia layers.

    Returns total trainable LoRA parameters added.
    """
    targets = [
        "W_q", "W_k", "W_r1", "W_o",
        "W_r2_q", "W_r2_k", "W_r2_v", "W_r2_o",
        "W_w1", "W_w2",
    ]
    added = 0
    for layer in model.model.layers:
        mha = layer.loom_mha
        for attr in targets:
            if hasattr(mha, attr):
                lin = getattr(mha, attr)
                if isinstance(lin, nn.Linear):
                    wrapped = LoRALinear(lin, rank=rank, alpha=alpha)
                    setattr(mha, attr, wrapped)
                    added += wrapped.lora_A.numel() + wrapped.lora_B.numel()
    return added


def _run_loom_layer_chunk(
    layer: nn.Module,
    x: torch.Tensor,
    M: torch.Tensor,
    M_prev: torch.Tensor,
    shift_valid: torch.Tensor,
    rope: Tuple[torch.Tensor, torch.Tensor],
    k_loc_prev: Optional[torch.Tensor],
    v_loc_prev: Optional[torch.Tensor],
    k_glob_past: Optional[torch.Tensor],
    v_glob_past: Optional[torch.Tensor],
    chunk_idx: int,
    chunk_size: int,
    n_kv_groups: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one LoomPythiaDecoderLayer on a W-token chunk with Joint-Softmax Local+Global TPA."""
    mha = layer.loom_mha
    x_ln1 = layer.ln_1(x)
    M_tilde = mha._m_shift_and_norm(x_ln1, M, M_prev, shift_valid)
    xr = F.gelu(mha.W_r1(x_ln1), approximate="tanh")

    q_tilde = mha._m_read(M_tilde, "q", x_ln1, xr, mha.c_qk)
    k_tilde = mha._m_read(M_tilde, "k", x_ln1, xr, mha.c_qk)
    v_loc_curr = mha._m_read(M_tilde, "v", x_ln1, xr, mha.c_vo)
    o_m = mha._m_read(M_tilde, "o", x_ln1, xr, mha.c_vo)

    qr = mha.W_q(x_ln1).unflatten(-1, (mha.n, -1))
    kr = mha.W_k(x_ln1).unflatten(-1, (mha.n, -1))
    q = mha.q_norm(torch.cat((q_tilde, qr), dim=-1))
    k_loc_curr = mha.k_norm(torch.cat((k_tilde, kr), dim=-1))
    cos, sin = rope
    q = torch.cat((q[..., : mha.d], apply_half_rope(q[..., mha.d :], cos, sin)), dim=-1)
    k_loc_curr = torch.cat(
        (k_loc_curr[..., : mha.d], apply_half_rope(k_loc_curr[..., mha.d :], cos, sin)),
        dim=-1,
    )
    q = q / math.sqrt(mha.d + mha.r_dim)

    attn_out = strictly_causal_joint_chunk_attention(
        q=q,
        k_loc_prev=k_loc_prev,
        v_loc_prev=v_loc_prev,
        k_loc_curr=k_loc_curr,
        v_loc_curr=v_loc_curr,
        k_glob_past=k_glob_past,
        v_glob_past=v_glob_past,
        chunk_idx=chunk_idx,
        chunk_size=chunk_size,
        n_kv_groups=n_kv_groups,
    )
    o = attn_out + o_m
    dx = mha.W_o(o.flatten(-2))

    x = x + dx
    h = layer.ln_2(x)
    if mha.write_M:
        content_a = torch.sigmoid(mha.W_wg(x_ln1))[..., None] * rms_norm_unit(o, mha.write_eps)
        km_a = rms_norm_unit(
            mha.W_w2(F.gelu(mha.W_w1(x_ln1), approximate="tanh")).unflatten(-1, (mha.n, -1)),
            mha.write_eps,
        )
        dM = torch.einsum("btnk,btnd->btkd", km_a, content_a)
        mem = (layer.ffn_m(h).float() / layer.ffn_divisor).to(h.dtype).unflatten(-1, (layer.n, -1))
        content_f = torch.sigmoid(layer.ffn_W_wg(h))[..., None] * mem
        km_f = rms_norm_unit(
            layer.ffn_W_w2(F.gelu(layer.ffn_W_w1(h), approximate="tanh")).unflatten(-1, (layer.n, -1)),
            layer.write_eps,
        )
        dM = dM + torch.einsum("btnk,btnd->btkd", km_f, content_f)
        M = M + dM

    x = x + layer.ffn_x(h)
    return x, M, k_loc_curr, v_loc_curr


class BlockRecurrentTPALoomPythia(nn.Module):
    """Wraps LoomPythiaForCausalLM with Chunk-128 Block-Recurrent Unified TPA-KV."""

    def __init__(
        self,
        base_model: nn.Module,
        chunk_size: int = 128,
        n_trunk_layers: int = 28,
        n_kv_groups: int = 8,
        rank_k: int = 16,
        rank_v: int = 16,
        use_grad_checkpoint: bool = True,
    ):
        super().__init__()
        self.base_model = base_model
        cfg = base_model.config
        self.cfg = cfg
        self.chunk_size = chunk_size
        self.n_layers = cfg.num_hidden_layers
        self.n_trunk_layers = n_trunk_layers
        self.n_kv_groups = n_kv_groups
        self.use_grad_checkpoint = use_grad_checkpoint

        dtype = next(base_model.parameters()).dtype
        device = next(base_model.parameters()).device
        self.tpa_writer = LoomTPAGlobalKVWriter(
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_hidden_layers,
            n_kv_groups=n_kv_groups,
            head_dim=cfg.head_dim,
            rope_dim=cfg.rope_dim,
            d_k=cfg.d_k,
            d_r=cfg.d_r,
            rank_k=rank_k,
            rank_v=rank_v,
            eps=cfg.layer_norm_eps,
            key_eps=cfg.read_key_eps,
            key_scale=cfg.read_key_scale,
            static_init=cfg.static_read_gate_init,
        ).to(device=device, dtype=dtype)

    def _run_layer_block(
        self,
        start_l: int,
        end_l: int,
        x: torch.Tensor,
        M: torch.Tensor,
        shift_valid: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        chunk_idx: int,
        k_glob_past: Optional[torch.Tensor],
        v_glob_past: Optional[torch.Tensor],
        prev_m_slice: Tuple[Optional[torch.Tensor], ...],
        prev_kl_slice: Tuple[Optional[torch.Tensor], ...],
        prev_vl_slice: Tuple[Optional[torch.Tensor], ...],
    ):
        """Execute a contiguous slice of layers [start_l, end_l) on one chunk."""
        next_m_list = []
        next_kl_list = []
        next_vl_list = []
        rope = (cos, sin)
        for idx, l_idx in enumerate(range(start_l, end_l)):
            layer = self.base_model.model.layers[l_idx]
            pm = prev_m_slice[idx]
            first = pm[:, None] if pm is not None else M[:, :1]
            M_prev = torch.cat((first, M[:, :-1]), dim=1)
            next_m_list.append(M[:, -1])

            kg_l = None if k_glob_past is None else k_glob_past[:, l_idx]
            vg_l = None if v_glob_past is None else v_glob_past[:, l_idx]
            x, M, kl_curr, vl_curr = _run_loom_layer_chunk(
                layer=layer,
                x=x,
                M=M,
                M_prev=M_prev,
                shift_valid=shift_valid,
                rope=rope,
                k_loc_prev=prev_kl_slice[idx],
                v_loc_prev=prev_vl_slice[idx],
                k_glob_past=kg_l,
                v_glob_past=vg_l,
                chunk_idx=chunk_idx,
                chunk_size=self.chunk_size,
                n_kv_groups=self.n_kv_groups,
            )
            next_kl_list.append(kl_curr)
            next_vl_list.append(vl_curr)
        return x, M, tuple(next_m_list), tuple(next_kl_list), tuple(next_vl_list)

    def _ckpt_layer_block(
        self,
        start_l: int,
        end_l: int,
        chunk_idx: int,
        x: torch.Tensor,
        M: torch.Tensor,
        shift_valid: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_glob_past: Optional[torch.Tensor],
        v_glob_past: Optional[torch.Tensor],
        *args,
    ):
        n_blk = end_l - start_l
        return self._run_layer_block(
            start_l,
            end_l,
            x,
            M,
            shift_valid,
            cos,
            sin,
            chunk_idx,
            k_glob_past,
            v_glob_past,
            args[:n_blk],
            args[n_blk : 2 * n_blk],
            args[2 * n_blk :],
        )

    def _ckpt_tpa_writer(
        self,
        x: torch.Tensor,
        M: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ):
        return self.tpa_writer(x, M, (cos, sin))

    def forward_chunks(
        self,
        input_ids: torch.Tensor,
        mode: str = "tpa_recurrent",
        oracle_k_glob: Optional[torch.Tensor] = None,
        oracle_v_glob: Optional[torch.Tensor] = None,
        block_ckpt_size: int = 4,
    ) -> torch.Tensor:
        """Run exact Chunk-W forward returning final hidden states [B, T, D].

        Modes:
          - "swa": SWA-W only (zero global KV)
          - "oracle_gqa": SWA-W + supplied precomputed [B, L, H_kv, T, d] global KV
          - "tpa_recurrent": exact Chunk-W Block-Recurrent Unified TPA-KV
        """
        B, T = input_ids.shape
        W = self.chunk_size
        assert T % W == 0, f"T={T} must be divisible by chunk_size={W}"
        n_chunks = T // W
        device = input_ids.device

        x_emb = self.base_model.model.embed_tokens(input_ids)
        rotary = self.base_model.model.layers[0].loom_mha.rotary

        prev_m: List[Optional[torch.Tensor]] = [None] * self.n_layers
        prev_kl: List[Optional[torch.Tensor]] = [None] * self.n_layers
        prev_vl: List[Optional[torch.Tensor]] = [None] * self.n_layers

        k_glob_chunks: List[torch.Tensor] = []
        v_glob_chunks: List[torch.Tensor] = []
        out_chunks: List[torch.Tensor] = []

        do_ckpt = self.use_grad_checkpoint and self.training

        for c in range(n_chunks):
            t0, t1 = c * W, (c + 1) * W
            x = x_emb[:, t0:t1]
            M = self.base_model.model.embed_write(x)
            pos = torch.arange(t0, t1, device=device)[None].expand(B, W)
            cos, sin = rotary.table(pos, x.dtype)
            shift_valid = torch.ones((B, W), dtype=torch.bool, device=device)
            if c == 0:
                shift_valid[:, 0] = False

            if mode == "swa" or c == 0:
                k_glob_past, v_glob_past = None, None
            elif mode == "oracle_gqa":
                assert oracle_k_glob is not None and oracle_v_glob is not None
                k_glob_past = oracle_k_glob[:, :, :, :t0, :]
                v_glob_past = oracle_v_glob[:, :, :, :t0, :]
            elif mode == "tpa_recurrent":
                k_glob_past = torch.cat(k_glob_chunks, dim=3)  # [B, L, H_kv, c*W, 100]
                v_glob_past = torch.cat(v_glob_chunks, dim=3)  # [B, L, H_kv, c*W, 80]
            else:
                raise ValueError(f"Unknown mode: {mode}")

            # 1. Recurrent Trunk layers [0, n_trunk_layers)
            for s_l in range(0, self.n_trunk_layers, block_ckpt_size):
                e_l = min(s_l + block_ckpt_size, self.n_trunk_layers)
                pm_s = tuple(prev_m[s_l:e_l])
                pkl_s = tuple(prev_kl[s_l:e_l])
                pvl_s = tuple(prev_vl[s_l:e_l])
                if do_ckpt:
                    fn = functools.partial(self._ckpt_layer_block, s_l, e_l, c)
                    x, M, nm, nkl, nvl = grad_checkpoint(
                        fn,
                        x,
                        M,
                        shift_valid,
                        cos,
                        sin,
                        k_glob_past,
                        v_glob_past,
                        *pm_s,
                        *pkl_s,
                        *pvl_s,
                        use_reentrant=False,
                    )
                else:
                    x, M, nm, nkl, nvl = self._run_layer_block(
                        s_l, e_l, x, M, shift_valid, cos, sin, c, k_glob_past, v_glob_past, pm_s, pkl_s, pvl_s
                    )
                prev_m[s_l:e_l] = list(nm)
                prev_kl[s_l:e_l] = list(nkl)
                prev_vl[s_l:e_l] = list(nvl)

            # 2. Unified Global TPA KV Writer after trunk completes (feeds chunks > c)
            if mode == "tpa_recurrent" and c < n_chunks - 1:
                if do_ckpt:
                    new_kg, new_vg = grad_checkpoint(
                        self._ckpt_tpa_writer,
                        x,
                        M,
                        cos,
                        sin,
                        use_reentrant=False,
                    )
                else:
                    new_kg, new_vg = self.tpa_writer(x, M, (cos, sin))
                k_glob_chunks.append(new_kg)
                v_glob_chunks.append(new_vg)

            # 3. Coda layers [n_trunk_layers, n_layers) — outside the recurrent cycle
            for s_l in range(self.n_trunk_layers, self.n_layers, block_ckpt_size):
                e_l = min(s_l + block_ckpt_size, self.n_layers)
                pm_s = tuple(prev_m[s_l:e_l])
                pkl_s = tuple(prev_kl[s_l:e_l])
                pvl_s = tuple(prev_vl[s_l:e_l])
                if do_ckpt:
                    fn = functools.partial(self._ckpt_layer_block, s_l, e_l, c)
                    x, M, nm, nkl, nvl = grad_checkpoint(
                        fn,
                        x,
                        M,
                        shift_valid,
                        cos,
                        sin,
                        k_glob_past,
                        v_glob_past,
                        *pm_s,
                        *pkl_s,
                        *pvl_s,
                        use_reentrant=False,
                    )
                else:
                    x, M, nm, nkl, nvl = self._run_layer_block(
                        s_l, e_l, x, M, shift_valid, cos, sin, c, k_glob_past, v_glob_past, pm_s, pkl_s, pvl_s
                    )
                prev_m[s_l:e_l] = list(nm)
                prev_kl[s_l:e_l] = list(nkl)
                prev_vl[s_l:e_l] = list(nvl)

            out_chunks.append(self.base_model.model.norm(x))

        return torch.cat(out_chunks, dim=1)

    def forward_logits_and_loss(
        self,
        input_ids: torch.Tensor,
        mode: str = "tpa_recurrent",
        oracle_k_glob: Optional[torch.Tensor] = None,
        oracle_v_glob: Optional[torch.Tensor] = None,
        return_per_pos: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute FP32 logits and exact NTP loss (optionally per-position [B, T-1])."""
        hidden = self.forward_chunks(
            input_ids,
            mode=mode,
            oracle_k_glob=oracle_k_glob,
            oracle_v_glob=oracle_v_glob,
        )
        lm_w = self.base_model.lm_head.weight
        logits = F.linear(hidden.to(lm_w.dtype), lm_w).float()  # differentiable FP32 logits [B, T, V]
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        if return_per_pos:
            per_pos = F.cross_entropy(
                shift_logits.transpose(1, 2), shift_labels, reduction="none"
            )  # [B, T-1]
            return logits, per_pos
        loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        return logits, loss

    @torch.no_grad()
    def extract_teacher_kv_and_trunk(
        self,
        input_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run exact full-attention LoomPythia forward to collect:
          - x_trunk [B, T, D], M_trunk [B, T, d_k, d] (after layer n_trunk_layers - 1)
          - k_all [B, L, n, T, 100] (post-QKNorm, post-RoPE)
          - v_all [B, L, n, T, 80]
          - logits [B, T, V] (FP32)
        """
        B, T = input_ids.shape
        device = input_ids.device
        x = self.base_model.model.embed_tokens(input_ids)
        pos = torch.arange(T, device=device)[None].expand(B, T)
        allowed = (torch.arange(T, device=device)[None, :] < torch.arange(T, device=device)[:, None])[None]
        shift_valid = torch.ones((B, T), dtype=torch.bool, device=device)
        shift_valid[:, 0] = False
        rope = self.base_model.model.layers[0].loom_mha.rotary.table(pos, x.dtype)
        M = self.base_model.model.embed_write(x)

        k_list, v_list = [], []
        x_trunk, M_trunk = None, None
        for i, layer in enumerate(self.base_model.model.layers):
            mha = layer.loom_mha
            M_prev = torch.cat((M[:, :1], M[:, :-1]), dim=1)
            x_ln1 = layer.ln_1(x)
            M_tilde = mha._m_shift_and_norm(x_ln1, M, M_prev, shift_valid)
            xr = F.gelu(mha.W_r1(x_ln1), approximate="tanh")

            q_tilde = mha._m_read(M_tilde, "q", x_ln1, xr, mha.c_qk)
            k_tilde = mha._m_read(M_tilde, "k", x_ln1, xr, mha.c_qk)
            v = mha._m_read(M_tilde, "v", x_ln1, xr, mha.c_vo)
            o_m = mha._m_read(M_tilde, "o", x_ln1, xr, mha.c_vo)

            qr = mha.W_q(x_ln1).unflatten(-1, (mha.n, -1))
            kr = mha.W_k(x_ln1).unflatten(-1, (mha.n, -1))
            q = mha.q_norm(torch.cat((q_tilde, qr), dim=-1))
            k = mha.k_norm(torch.cat((k_tilde, kr), dim=-1))
            cos, sin = rope
            q = torch.cat((q[..., : mha.d], apply_half_rope(q[..., mha.d :], cos, sin)), dim=-1)
            k = torch.cat((k[..., : mha.d], apply_half_rope(k[..., mha.d :], cos, sin)), dim=-1)
            q_scaled = q / math.sqrt(mha.d + mha.r_dim)

            k_list.append(k.transpose(1, 2))  # [B, n, T, 100]
            v_list.append(v.transpose(1, 2))  # [B, n, T, 80]

            empty = ~allowed.any(-1)
            mask = (allowed | empty[..., None])[:, None]
            y = F.scaled_dot_product_attention(
                q_scaled.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, scale=1.0
            ).transpose(1, 2)
            y = y.masked_fill(empty[..., None, None], 0)
            o = y + o_m
            dx = mha.W_o(o.flatten(-2))

            x = x + dx
            h = layer.ln_2(x)
            if mha.write_M:
                content_a = torch.sigmoid(mha.W_wg(x_ln1))[..., None] * rms_norm_unit(o, mha.write_eps)
                km_a = rms_norm_unit(
                    mha.W_w2(F.gelu(mha.W_w1(x_ln1), approximate="tanh")).unflatten(-1, (mha.n, -1)),
                    mha.write_eps,
                )
                dM = torch.einsum("btnk,btnd->btkd", km_a, content_a)
                mem = (layer.ffn_m(h).float() / layer.ffn_divisor).to(h.dtype).unflatten(-1, (layer.n, -1))
                content_f = torch.sigmoid(layer.ffn_W_wg(h))[..., None] * mem
                km_f = rms_norm_unit(
                    layer.ffn_W_w2(F.gelu(layer.ffn_W_w1(h), approximate="tanh")).unflatten(-1, (layer.n, -1)),
                    layer.write_eps,
                )
                dM = dM + torch.einsum("btnk,btnd->btkd", km_f, content_f)
                M = M + dM
            x = x + layer.ffn_x(h)

            if i == self.n_trunk_layers - 1:
                x_trunk = x.clone()
                M_trunk = M.clone()

        logits = self.base_model.compute_logits(self.base_model.model.norm(x))
        k_all = torch.stack(k_list, dim=1)  # [B, L, n, T, 100]
        v_all = torch.stack(v_list, dim=1)  # [B, L, n, T, 80]
        return x_trunk, M_trunk, k_all, v_all, logits
