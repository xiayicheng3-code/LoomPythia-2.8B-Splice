"""Fused H100/Blackwell kernels for Block-Recurrent Unified TPA-KV LoomPythia-2.8B.

Implements four correctness-gated, zero-recompile torch.compile refinements:
  1. `joint_chunk_flash_attn`: Zero-HBM-logits Joint-Softmax attention combining native
     FlashAttention-2 4:1 GQA (bottom-right causal global TPA, `j <= (c-1)*W + i`) with
     local SWA-W (`W x 2W`), using exact `(O_merged, L_merged)` online-softmax backward
     so both global and local branches receive exact joint gradients without materializing
     `[B, 32, W, T_past]` logits.
  2. Stateless pure-tensor `_pre_attn_pure` & `_post_attn_write_pure` compiled ONCE and
     reused across all 32 layers x all 16 chunks (ZERO nn.Module guards, ZERO recompiles!),
     fusing LN + MShift + MNorm + single-matmul 4-arm MRead + QKNorm + RoPE, and pairing
     with Caiyun-AI's zero-spill Triton `loom_write_triton` in `M_tr [B, W, d=80, d_k=64]`.
  3. `chunked_linear_cross_entropy`: exact FP32 linear + CE in token slices to avoid
     materializing `[B, T, 50304]` FP32 logits (saves ~13 GB VRAM at B=16, T=2048).
  4. `merge_lora_in_place`: folds trained Stage-2 LoRA adapters into base `nn.Linear` weights
     for zero-overhead full-backbone Option C-2 training.
"""

from __future__ import annotations

import functools
import math
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from splice.loom_tpa_surgery import (
    LoRALinear,
    LoomTPAGlobalKVWriter,
    apply_half_rope,
    rms_norm_unit,
)

# Make Caiyun-AI's fused Triton training ops importable
_LOOM_REF_PT = str(Path(__file__).resolve().parent / "loomformer_ref" / "pytorch")
if _LOOM_REF_PT not in sys.path:
    sys.path.insert(0, _LOOM_REF_PT)

from training.triton_ops import loom_write_triton  # noqa: E402

_NEG_INF = -1e30
_FA_HEAD_DIM = 128

_MASK_CACHE: dict = {}
_ZERO_WB_CACHE: dict = {}


def _get_local_window_mask(W: int, device: torch.device) -> torch.Tensor:
    """Strictly-causal W-window mask on [W, 2W]: valid iff i + 1 <= j <= W + i - 1."""
    key = ("loc_2w", W, device)
    m = _MASK_CACHE.get(key)
    if m is None:
        idx_i = torch.arange(W, device=device)[:, None]
        idx_j = torch.arange(2 * W, device=device)[None, :]
        m = (idx_j >= idx_i + 1) & (idx_j <= W + idx_i - 1)
        _MASK_CACHE[key] = m
    return m


def _get_chunk0_mask(W: int, device: torch.device) -> torch.Tensor:
    """Strictly-causal mask on [W, W]: valid iff j < i."""
    key = ("loc_c0", W, device)
    m = _MASK_CACHE.get(key)
    if m is None:
        idx_i = torch.arange(W, device=device)[:, None]
        idx_j = torch.arange(W, device=device)[None, :]
        m = idx_j < idx_i
        _MASK_CACHE[key] = m
    return m


def _get_zero_wb(n_heads: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (n_heads, device, dtype)
    z = _ZERO_WB_CACHE.get(key)
    if z is None:
        z = torch.zeros(2 * n_heads, device=device, dtype=dtype)
        _ZERO_WB_CACHE[key] = z
    return z


# ==============================================================================
# 1. Exact Joint-Softmax FlashAttention-2 (Native 4:1 GQA Global + Local Wx2W)
# ==============================================================================

def _local_2w_fwd_core(
    q_h: torch.Tensor, k_loc: torch.Tensor, v_loc: torch.Tensor, loc_mask: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    logits_loc = torch.matmul(q_h, k_loc.transpose(-2, -1)).float()
    logits_loc = logits_loc.masked_fill(~loc_mask[None, None], _NEG_INF)
    lse_loc = torch.logsumexp(logits_loc, dim=-1)
    p_loc = torch.softmax(logits_loc, dim=-1).to(q_h.dtype)
    out_loc = torch.matmul(p_loc, v_loc).float()
    return out_loc, lse_loc


def _local_2w_bwd_core(
    do_h: torch.Tensor,
    q_h: torch.Tensor,
    k_loc: torch.Tensor,
    v_loc: torch.Tensor,
    out_merged: torch.Tensor,
    lse_merged: torch.Tensor,
    loc_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    D_merged = (out_merged.float() * do_h.float()).sum(dim=-1, keepdim=True)
    logits_loc = torch.matmul(q_h, k_loc.transpose(-2, -1)).float()
    p_loc_joint = torch.exp(logits_loc - lse_merged[..., None]).masked_fill(~loc_mask[None, None], 0.0)
    dv_loc = torch.matmul(p_loc_joint.to(do_h.dtype).transpose(-2, -1), do_h)
    dp_loc = torch.matmul(do_h.float(), v_loc.float().transpose(-2, -1))
    ds_loc = (p_loc_joint * (dp_loc - D_merged)).to(q_h.dtype)
    dq_loc = torch.matmul(ds_loc, k_loc)
    dk_loc = torch.matmul(ds_loc.transpose(-2, -1), q_h)
    return dq_loc, dk_loc, dv_loc


_compiled_local_2w_fwd = None
_compiled_local_2w_bwd = None


def _get_local_2w_fns(compiled: bool):
    global _compiled_local_2w_fwd, _compiled_local_2w_bwd
    if not compiled:
        return _local_2w_fwd_core, _local_2w_bwd_core
    if _compiled_local_2w_fwd is None:
        _compiled_local_2w_fwd = torch.compile(_local_2w_fwd_core)
        _compiled_local_2w_bwd = torch.compile(_local_2w_bwd_core)
    return _compiled_local_2w_fwd, _compiled_local_2w_bwd


class _JointChunkFlashAttnFn(torch.autograd.Function):
    """Exact Joint-Softmax autograd combining Native GQA FlashAttention-2 + Local 128x256."""

    @staticmethod
    def forward(ctx, q, k_prev, v_prev, k_curr, v_curr, k_glob_128, v_glob_128, compile_local: bool):
        B, W, H, qk_dim = q.shape
        v_dim = v_curr.shape[-1]
        pad_qk = _FA_HEAD_DIM - qk_dim

        q_h = q.transpose(1, 2)
        k_loc = torch.cat((k_prev, k_curr), dim=1).transpose(1, 2).contiguous()
        v_loc = torch.cat((v_prev, v_curr), dim=1).transpose(1, 2).contiguous()

        loc_mask = _get_local_window_mask(W, q.device)
        loc_fwd, _ = _get_local_2w_fns(compile_local)
        out_loc, lse_loc = loc_fwd(q_h, k_loc, v_loc, loc_mask)

        # Global native 4:1 GQA FlashAttention-2 (bottom-right causal: j <= (c-1)*W + i)
        q_fa = F.pad(q_h, (0, pad_qk)).contiguous()
        kg_c = k_glob_128 if k_glob_128.is_contiguous() else k_glob_128.contiguous()
        vg_c = v_glob_128 if v_glob_128.is_contiguous() else v_glob_128.contiguous()
        out_glob_fa, lse_glob, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            q_fa, kg_c, vg_c, dropout_p=0.0, is_causal=True, scale=1.0
        )
        out_glob = out_glob_fa[..., :v_dim].float()

        lse_merged = torch.logaddexp(lse_loc, lse_glob)
        w_loc = torch.exp(lse_loc - lse_merged)
        w_glob = torch.exp(lse_glob - lse_merged)
        out_merged = (w_loc[..., None] * out_loc + w_glob[..., None] * out_glob).to(q.dtype).contiguous()

        ctx.save_for_backward(q_h, k_loc, v_loc, q_fa, kg_c, vg_c, out_merged, lse_merged)
        ctx.meta = (W, qk_dim, v_dim, compile_local)
        return out_merged.transpose(1, 2)

    @staticmethod
    def backward(ctx, grad_out):
        q_h, k_loc, v_loc, q_fa, kg_c, vg_c, out_merged, lse_merged = ctx.saved_tensors
        W, qk_dim, v_dim, compile_local = ctx.meta
        T_past = kg_c.shape[2]
        pad_v = _FA_HEAD_DIM - v_dim

        do_h = grad_out.transpose(1, 2)

        # 1. Exact Global FlashAttention-2 backward using (out_merged, lse_merged)
        do_fa = F.pad(do_h, (0, pad_v)).contiguous()
        om_fa = F.pad(out_merged, (0, pad_v)).contiguous()
        ps = torch.zeros((), dtype=torch.int64, device="cpu")
        po = torch.zeros((), dtype=torch.int64, device="cpu")
        dq_g, dk_glob, dv_glob = torch.ops.aten._scaled_dot_product_flash_attention_backward(
            do_fa, q_fa, kg_c, vg_c, om_fa, lse_merged,
            None, None, W, T_past, 0.0, True, ps, po, scale=1.0
        )
        dq_glob = dq_g[..., :qk_dim]

        # 2. Exact Local 128x256 backward using the SAME (out_merged, lse_merged)
        loc_mask = _get_local_window_mask(W, q_h.device)
        _, loc_bwd = _get_local_2w_fns(compile_local)
        dq_loc, dk_loc, dv_loc = loc_bwd(do_h, q_h, k_loc, v_loc, out_merged, lse_merged, loc_mask)

        dq = (dq_glob + dq_loc).transpose(1, 2)
        dk_prev = dk_loc[:, :, :W].transpose(1, 2)
        dk_curr = dk_loc[:, :, W:].transpose(1, 2)
        dv_prev = dv_loc[:, :, :W].transpose(1, 2)
        dv_curr = dv_loc[:, :, W:].transpose(1, 2)
        return dq, dk_prev, dv_prev, dk_curr, dv_curr, dk_glob, dv_glob, None


def fast_strictly_causal_joint_chunk_attention(
    q: torch.Tensor,
    k_loc_prev: Optional[torch.Tensor],
    v_loc_prev: Optional[torch.Tensor],
    k_loc_curr: torch.Tensor,
    v_loc_curr: torch.Tensor,
    k_glob_128: Optional[torch.Tensor],
    v_glob_128: Optional[torch.Tensor],
    compile_local: bool = False,
) -> torch.Tensor:
    """Fast exact Joint-Softmax attention for all chunks (c == 0, SWA, and c >= 1 TPA)."""
    B, W, H, _ = q.shape
    if k_glob_128 is not None and k_loc_prev is not None:
        return _JointChunkFlashAttnFn.apply(
            q, k_loc_prev, v_loc_prev, k_loc_curr, v_loc_curr, k_glob_128, v_glob_128, compile_local
        )

    # Local-only path (chunk c == 0 or SWA mode)
    q_h = q.transpose(1, 2)
    if k_loc_prev is not None:
        k_loc = torch.cat((k_loc_prev, k_loc_curr), dim=1).transpose(1, 2)
        v_loc = torch.cat((v_loc_prev, v_loc_curr), dim=1).transpose(1, 2)
        mask = _get_local_window_mask(W, q.device)
        logits = torch.matmul(q_h, k_loc.transpose(-2, -1)).float()
        logits = logits.masked_fill(~mask[None, None], _NEG_INF)
        p = torch.softmax(logits, dim=-1).to(q.dtype)
        return torch.matmul(p, v_loc).transpose(1, 2)
    else:
        k_loc = k_loc_curr.transpose(1, 2)
        v_loc = v_loc_curr.transpose(1, 2)
        mask = _get_chunk0_mask(W, q.device)
        logits = torch.matmul(q_h, k_loc.transpose(-2, -1)).float()
        logits = logits.masked_fill(~mask[None, None], _NEG_INF)
        p = torch.softmax(logits, dim=-1).masked_fill(~mask[None, None], 0.0).to(q.dtype)
        return torch.matmul(p, v_loc).transpose(1, 2)


# ==============================================================================
# 2. Pure-Tensor Stateless Pre-Attn & Post-Attn Functions (ZERO Recompiles!)
# ==============================================================================

def _pre_attn_pure(
    x: torch.Tensor,
    M_tr: torch.Tensor,
    M_prev_tr: torch.Tensor,
    shift_valid: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    ln1_w: torch.Tensor,
    ln1_b: torch.Tensor,
    w_sg: torch.Tensor,
    b_sg: torch.Tensor,
    w_r1: torch.Tensor,
    w_q: torch.Tensor,
    b_q: torch.Tensor,
    w_k: torch.Tensor,
    b_k: torch.Tensor,
    w_r2_q: torch.Tensor, b_r2_q: torch.Tensor,
    w_r2_k: torch.Tensor, b_r2_k: torch.Tensor,
    w_r2_v: torch.Tensor, b_r2_v: torch.Tensor,
    w_r2_o: torch.Tensor, b_r2_o: torch.Tensor,
    w_rg_q: torch.Tensor, b_rg_q: torch.Tensor,
    w_rg_k: torch.Tensor, b_rg_k: torch.Tensor,
    w_rg_v: torch.Tensor, b_rg_v: torch.Tensor,
    w_rg_o: torch.Tensor, b_rg_o: torch.Tensor,
    w_rgb_q: torch.Tensor, b_rgb_q: torch.Tensor,
    w_rgb_k: torch.Tensor, b_rgb_k: torch.Tensor,
    w_rgb_v: torch.Tensor, b_rgb_v: torch.Tensor,
    w_rgb_o: torch.Tensor, b_rgb_o: torch.Tensor,
    q_bar_q: torch.Tensor, q_bar_k: torch.Tensor,
    q_bar_v: torch.Tensor, q_bar_o: torch.Tensor,
    c_qk: torch.Tensor,
    c_vo: torch.Tensor,
    qn_w: torch.Tensor,
    kn_w: torch.Tensor,
    eps: float,
    key_eps: float,
    key_scale: float,
    static_scale: float,
    n: int,
    d: int,
    d_k: int,
    r_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-tensor pre-attention: fixed shape across ALL 32 layers x ALL 16 chunks -> compiles ONCE!"""
    D = x.shape[-1]
    x_ln1 = F.layer_norm(x, (D,), ln1_w, ln1_b, eps)

    # MShift + MNorm on M_tr [B, W, d=80, d_k=64]
    s = torch.sigmoid(F.linear(x_ln1, w_sg, b_sg).float()).to(M_tr.dtype)[:, :, None, :]
    mixed = (1.0 - s) * M_tr + s * M_prev_tr
    M_s = torch.where(shift_valid[:, :, None, None], mixed, M_tr)
    f_m = M_s.float()
    M_tilde_tr = (f_m * torch.rsqrt(f_m.pow(2).mean((-2, -1), keepdim=True) + eps)).to(M_tr.dtype)

    xr = F.gelu(F.linear(x_ln1, w_r1), approximate="tanh")

    # Batched 4-arm MRead: one GEMM for R_all @ M_tilde_tr^T
    def _arm_key(w_r2, b_r2, w_rg, b_rg, w_rgb, b_rgb, q_bar):
        r_raw = F.linear(xr, w_r2, b_r2).unflatten(-1, (n, d_k))
        r_f = r_raw.float()
        r_dyn = (r_f * torch.rsqrt(r_f.pow(2).mean(-1, keepdim=True) + key_eps)).to(r_raw.dtype)
        g_dyn = (key_scale * torch.sigmoid(F.linear(x_ln1, w_rg, b_rg)))[..., None]
        g_stat = (static_scale * torch.sigmoid(F.linear(x_ln1, w_rgb, b_rgb)))[..., None]
        return (g_dyn * r_dyn + g_stat * q_bar.to(r_dyn.dtype)[None, None]).to(M_tilde_tr.dtype)

    R_all = torch.cat(
        (
            _arm_key(w_r2_q, b_r2_q, w_rg_q, b_rg_q, w_rgb_q, b_rgb_q, q_bar_q),
            _arm_key(w_r2_k, b_r2_k, w_rg_k, b_rg_k, w_rgb_k, b_rgb_k, q_bar_k),
            _arm_key(w_r2_v, b_r2_v, w_rg_v, b_rg_v, w_rgb_v, b_rgb_v, q_bar_v),
            _arm_key(w_r2_o, b_r2_o, w_rg_o, b_rg_o, w_rgb_o, b_rgb_o, q_bar_o),
        ),
        dim=2,
    )  # [B, W, 4*n, d_k]
    reads = torch.matmul(R_all, M_tilde_tr.transpose(-2, -1))  # [B, W, 4*n, d]
    q_r, k_r, v_r, o_r = reads.split(n, dim=2)
    c_qk_f = c_qk.float()
    c_vo_f = c_vo.float()
    q_tilde = (q_r.float() * c_qk_f).to(x_ln1.dtype)
    k_tilde = (k_r.float() * c_qk_f).to(x_ln1.dtype)
    v_loc_curr = (v_r.float() * c_vo_f).to(x_ln1.dtype)
    o_m = (o_r.float() * c_vo_f).to(x_ln1.dtype)

    qr = F.linear(x_ln1, w_q, b_q).unflatten(-1, (n, r_dim))
    kr = F.linear(x_ln1, w_k, b_k).unflatten(-1, (n, r_dim))
    q_cat = torch.cat((q_tilde, qr), dim=-1)
    k_cat = torch.cat((k_tilde, kr), dim=-1)

    # ScaledRMSNorm (LoomPythia QKNorm)
    qf = q_cat.float()
    q_n = (qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + eps)).to(q_cat.dtype) * qn_w
    kf = k_cat.float()
    k_n = (kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + eps)).to(k_cat.dtype) * kn_w

    # RoPE on last r_dim=20 dims + scale Q by 1/sqrt(100)
    qa, qb = q_n[..., d:].chunk(2, dim=-1)
    q_rot = torch.cat((qa * cos - qb * sin, qb * cos + qa * sin), dim=-1)
    q = torch.cat((q_n[..., :d], q_rot), dim=-1) * (1.0 / math.sqrt(d + r_dim))

    ka, kb = k_n[..., d:].chunk(2, dim=-1)
    k_rot = torch.cat((ka * cos - kb * sin, kb * cos + ka * sin), dim=-1)
    k_loc_curr = torch.cat((k_n[..., :d], k_rot), dim=-1)
    return x_ln1, q, k_loc_curr, v_loc_curr, o_m


def _post_attn_prep_write_pure(
    x: torch.Tensor,
    x_ln1: torch.Tensor,
    attn_out: torch.Tensor,
    o_m: torch.Tensor,
    w_o: torch.Tensor, b_o: torch.Tensor,
    ln2_w: torch.Tensor, ln2_b: torch.Tensor,
    w_wg: torch.Tensor, b_wg: torch.Tensor,
    w_w1: torch.Tensor, w_w2: torch.Tensor, b_w2: torch.Tensor,
    ffn_m_w1: torch.Tensor,
    ffn_m_w2: torch.Tensor,
    ffn_wg_w: torch.Tensor, ffn_wg_b: torch.Tensor,
    ffn_w1: torch.Tensor, ffn_w2: torch.Tensor, ffn_b2: torch.Tensor,
    ffn_x_w1: torch.Tensor, ffn_x_b1: torch.Tensor,
    ffn_x_w2: torch.Tensor, ffn_x_b2: torch.Tensor,
    eps: float,
    ffn_divisor: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-tensor post-attn + FFN + write-port prep (fixed shape across all 31 write layers -> compiles ONCE!)."""
    D = x.shape[-1]
    o = attn_out + o_m
    x = x + F.linear(o.flatten(-2), w_o, b_o)
    h = F.layer_norm(x, (D,), ln2_w, ln2_b, eps)

    g1 = F.linear(x_ln1, w_wg, b_wg)
    a1 = F.linear(F.gelu(F.linear(x_ln1, w_w1), approximate="tanh"), w_w2, b_w2)

    fm_h = F.gelu(F.linear(h, ffn_m_w1))
    mem = (F.linear(fm_h, ffn_m_w2).float() / ffn_divisor).to(h.dtype)
    g2 = F.linear(h, ffn_wg_w, ffn_wg_b)
    a2 = F.linear(F.gelu(F.linear(h, ffn_w1), approximate="tanh"), ffn_w2, ffn_b2)

    fx_h = F.gelu(F.linear(h, ffn_x_w1, ffn_x_b1))
    x_out = x + F.linear(fx_h, ffn_x_w2, ffn_x_b2)
    return x_out, o, g1, a1, mem, g2, a2


def _post_attn_last_pure(
    x: torch.Tensor,
    attn_out: torch.Tensor,
    o_m: torch.Tensor,
    w_o: torch.Tensor, b_o: torch.Tensor,
    ln2_w: torch.Tensor, ln2_b: torch.Tensor,
    ffn_x_w1: torch.Tensor, ffn_x_b1: torch.Tensor,
    ffn_x_w2: torch.Tensor, ffn_x_b2: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    D = x.shape[-1]
    o = attn_out + o_m
    x = x + F.linear(o.flatten(-2), w_o, b_o)
    h = F.layer_norm(x, (D,), ln2_w, ln2_b, eps)
    fx_h = F.gelu(F.linear(h, ffn_x_w1, ffn_x_b1))
    return x + F.linear(fx_h, ffn_x_w2, ffn_x_b2)


_compiled_pre_attn = None
_compiled_post_write = None
_compiled_post_last = None


def _get_layer_fns(compiled: bool):
    global _compiled_pre_attn, _compiled_post_write, _compiled_post_last
    if not compiled:
        return _pre_attn_pure, _post_attn_prep_write_pure, _post_attn_last_pure
    if _compiled_pre_attn is None:
        _compiled_pre_attn = torch.compile(_pre_attn_pure)
        _compiled_post_write = torch.compile(_post_attn_prep_write_pure)
        _compiled_post_last = torch.compile(_post_attn_last_pure)
    return _compiled_pre_attn, _compiled_post_write, _compiled_post_last


def fast_run_loom_layer_chunk(
    layer: nn.Module,
    x: torch.Tensor,
    M_tr: torch.Tensor,
    M_prev_tr: torch.Tensor,
    shift_valid: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_loc_prev: Optional[torch.Tensor],
    v_loc_prev: Optional[torch.Tensor],
    k_glob_128: Optional[torch.Tensor],
    v_glob_128: Optional[torch.Tensor],
    use_triton_write: bool = True,
    compile_ops: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one LoomPythiaDecoderLayer with zero-recompile compiled pure-tensor blocks + Joint FA-2 + Triton MWrite."""
    mha = layer.loom_mha
    B, W = x.shape[:2]
    n, d, d_k, r_dim = mha.n, mha.d, mha.d_k, mha.r_dim
    pre_fn, post_w_fn, post_l_fn = _get_layer_fns(compile_ops)

    x_ln1, q, k_loc_curr, v_loc_curr, o_m = pre_fn(
        x, M_tr, M_prev_tr, shift_valid, cos, sin,
        layer.ln_1.weight, layer.ln_1.bias,
        mha.W_sg.weight, mha.W_sg.bias,
        mha.W_r1.weight,
        mha.W_q.weight, mha.W_q.bias,
        mha.W_k.weight, mha.W_k.bias,
        mha.W_r2_q.weight, mha.W_r2_q.bias,
        mha.W_r2_k.weight, mha.W_r2_k.bias,
        mha.W_r2_v.weight, mha.W_r2_v.bias,
        mha.W_r2_o.weight, mha.W_r2_o.bias,
        mha.W_rg_q.weight, mha.W_rg_q.bias,
        mha.W_rg_k.weight, mha.W_rg_k.bias,
        mha.W_rg_v.weight, mha.W_rg_v.bias,
        mha.W_rg_o.weight, mha.W_rg_o.bias,
        mha.W_rg_bar_q.weight, mha.W_rg_bar_q.bias,
        mha.W_rg_bar_k.weight, mha.W_rg_bar_k.bias,
        mha.W_rg_bar_v.weight, mha.W_rg_bar_v.bias,
        mha.W_rg_bar_o.weight, mha.W_rg_bar_o.bias,
        mha.q_bar_q, mha.q_bar_k, mha.q_bar_v, mha.q_bar_o,
        mha.c_qk, mha.c_vo,
        mha.q_norm.weight, mha.k_norm.weight,
        float(mha.eps), float(mha.key_eps), float(mha.key_scale), float(1.1 / mha.static_init),
        n, d, d_k, r_dim,
    )

    attn_out = fast_strictly_causal_joint_chunk_attention(
        q=q,
        k_loc_prev=k_loc_prev,
        v_loc_prev=v_loc_prev,
        k_loc_curr=k_loc_curr,
        v_loc_curr=v_loc_curr,
        k_glob_128=k_glob_128,
        v_glob_128=v_glob_128,
        compile_local=compile_ops,
    )

    if mha.write_M:
        x_out, o, g1, a1, mem, g2, a2 = post_w_fn(
            x, x_ln1, attn_out, o_m,
            mha.W_o.weight, mha.W_o.bias,
            layer.ln_2.weight, layer.ln_2.bias,
            mha.W_wg.weight, mha.W_wg.bias,
            mha.W_w1.weight, mha.W_w2.weight, mha.W_w2.bias,
            layer.ffn_m.fc_in.weight,
            layer.ffn_m.fc_out.weight,
            layer.ffn_W_wg.weight, layer.ffn_W_wg.bias,
            layer.ffn_W_w1.weight, layer.ffn_W_w2.weight, layer.ffn_W_w2.bias,
            layer.ffn_x.fc_in.weight, layer.ffn_x.fc_in.bias,
            layer.ffn_x.fc_out.weight, layer.ffn_x.fc_out.bias,
            float(mha.eps), float(layer.ffn_divisor),
        )
        if use_triton_write and M_tr.is_cuda and M_tr.dtype == torch.bfloat16:
            rows = B * W
            wb = _get_zero_wb(n, M_tr.device, M_tr.dtype)
            M_new_flat = loom_write_triton(
                M_tr.reshape(rows, d * d_k),
                o.reshape(rows, n * d),
                g1.reshape(rows, n),
                a1.reshape(rows, n * d_k),
                mem.reshape(rows, n * d),
                g2.reshape(rows, n),
                a2.reshape(rows, n * d_k),
                wb,
                n, d, d_k, float(mha.write_eps),
            )
            M_tr = M_new_flat.reshape(B, W, d, d_k)
        else:
            c1 = torch.sigmoid(g1)[..., None] * rms_norm_unit(o, mha.write_eps)
            k1 = rms_norm_unit(a1.unflatten(-1, (n, d_k)), mha.write_eps)
            c2 = torch.sigmoid(g2)[..., None] * mem.unflatten(-1, (n, d))
            k2 = rms_norm_unit(a2.unflatten(-1, (n, d_k)), layer.write_eps)
            M_tr = M_tr + torch.matmul(c1.transpose(-2, -1), k1) + torch.matmul(c2.transpose(-2, -1), k2)
        return x_out, M_tr, k_loc_curr, v_loc_curr
    else:
        x_out = post_l_fn(
            x, attn_out, o_m,
            mha.W_o.weight, mha.W_o.bias,
            layer.ln_2.weight, layer.ln_2.bias,
            layer.ffn_x.fc_in.weight, layer.ffn_x.fc_in.bias,
            layer.ffn_x.fc_out.weight, layer.ffn_x.fc_out.bias,
            float(mha.eps),
        )
        return x_out, M_tr, k_loc_curr, v_loc_curr


# ==============================================================================
# 3. Chunked Exact FP32 Linear Cross-Entropy (Saves ~13 GB VRAM at B=16, T=2048)
# ==============================================================================

def _ce_slice(h_slice: torch.Tensor, lm_w: torch.Tensor, t_slice: torch.Tensor) -> torch.Tensor:
    logits = F.linear(h_slice, lm_w).float()
    return F.cross_entropy(logits, t_slice, reduction="sum")


def chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    lm_w: torch.Tensor,
    targets: torch.Tensor,
    slice_tokens: int = 512,
    use_ckpt: bool = True,
) -> torch.Tensor:
    """Compute exact mean FP32 cross-entropy over shifted [B, T-1] tokens without full logits."""
    h_flat = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
    t_flat = targets[:, 1:].reshape(-1)
    n_tok = h_flat.shape[0]
    total_loss = h_flat.new_zeros((), dtype=torch.float32)
    for s in range(0, n_tok, slice_tokens):
        e = min(s + slice_tokens, n_tok)
        if use_ckpt and torch.is_grad_enabled():
            total_loss = total_loss + grad_checkpoint(
                _ce_slice, h_flat[s:e], lm_w, t_flat[s:e], use_reentrant=False
            )
        else:
            total_loss = total_loss + _ce_slice(h_flat[s:e], lm_w, t_flat[s:e])
    return total_loss / float(n_tok)


# ==============================================================================
# 4. Merge Stage-2 LoRA into Base nn.Linear Weights (Zero-Overhead Full Unfreeze)
# ==============================================================================

@torch.no_grad()
def merge_lora_in_place(model: nn.Module) -> int:
    """Fold every LoRALinear into its underlying nn.Linear and unwrap it in-place."""
    merged = 0
    for layer in model.model.layers:
        mha = layer.loom_mha
        for attr in list(mha._modules.keys()):
            mod = mha._modules[attr]
            if isinstance(mod, LoRALinear):
                base = mod.base
                delta = (mod.lora_B.float() @ mod.lora_A.float()) * mod.scale
                base.weight.data.add_(delta.to(base.weight.dtype))
                setattr(mha, attr, base)
                merged += 1
    return merged


# ==============================================================================
# 5. Fast Block-Recurrent Wrapper
# ==============================================================================

class FastBlockRecurrentTPALoomPythia(nn.Module):
    """High-throughput drop-in replacement for BlockRecurrentTPALoomPythia using fused kernels."""

    def __init__(
        self,
        base_model: nn.Module,
        tpa_writer: Optional[LoomTPAGlobalKVWriter] = None,
        chunk_size: int = 128,
        n_trunk_layers: int = 28,
        n_kv_groups: int = 8,
        rank_k: int = 16,
        rank_v: int = 16,
        use_grad_checkpoint: bool = True,
        use_triton_write: bool = True,
        compile_layers: bool = False,
        compile_tpa: bool = False,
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
        self.use_triton_write = use_triton_write
        self.compile_layers = compile_layers

        if tpa_writer is not None:
            self.tpa_writer = tpa_writer
        else:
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

        self._tpa_fwd_fn = (
            torch.compile(self._tpa_pad_forward)
            if compile_tpa
            else self._tpa_pad_forward
        )

    def _tpa_pad_forward(
        self,
        x: torch.Tensor,
        M_tr: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        kg, vg = self.tpa_writer(x, M_tr.transpose(-2, -1), (cos, sin))
        pad_qk = _FA_HEAD_DIM - kg.shape[-1]
        pad_v = _FA_HEAD_DIM - vg.shape[-1]
        return F.pad(kg, (0, pad_qk)), F.pad(vg, (0, pad_v))

    def _run_layer_block(
        self,
        start_l: int,
        end_l: int,
        x: torch.Tensor,
        M_tr: torch.Tensor,
        shift_valid: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_glob_128: Optional[torch.Tensor],
        v_glob_128: Optional[torch.Tensor],
        prev_m_slice: Tuple[Optional[torch.Tensor], ...],
        prev_kl_slice: Tuple[Optional[torch.Tensor], ...],
        prev_vl_slice: Tuple[Optional[torch.Tensor], ...],
    ):
        next_m_list = []
        next_kl_list = []
        next_vl_list = []
        for idx, l_idx in enumerate(range(start_l, end_l)):
            layer = self.base_model.model.layers[l_idx]
            pm = prev_m_slice[idx]
            first = pm[:, None] if pm is not None else M_tr[:, :1]
            M_prev_tr = torch.cat((first, M_tr[:, :-1]), dim=1)
            next_m_list.append(M_tr[:, -1])

            kg_l = None if k_glob_128 is None else k_glob_128[:, l_idx]
            vg_l = None if v_glob_128 is None else v_glob_128[:, l_idx]
            x, M_tr, kl_curr, vl_curr = fast_run_loom_layer_chunk(
                layer=layer,
                x=x,
                M_tr=M_tr,
                M_prev_tr=M_prev_tr,
                shift_valid=shift_valid,
                cos=cos,
                sin=sin,
                k_loc_prev=prev_kl_slice[idx],
                v_loc_prev=prev_vl_slice[idx],
                k_glob_128=kg_l,
                v_glob_128=vg_l,
                use_triton_write=self.use_triton_write,
                compile_ops=self.compile_layers,
            )
            next_kl_list.append(kl_curr)
            next_vl_list.append(vl_curr)
        return x, M_tr, tuple(next_m_list), tuple(next_kl_list), tuple(next_vl_list)

    def _ckpt_layer_block(
        self,
        start_l: int,
        end_l: int,
        x: torch.Tensor,
        M_tr: torch.Tensor,
        shift_valid: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_glob_128: Optional[torch.Tensor],
        v_glob_128: Optional[torch.Tensor],
        *args,
    ):
        n_blk = end_l - start_l
        return self._run_layer_block(
            start_l, end_l, x, M_tr, shift_valid, cos, sin, k_glob_128, v_glob_128,
            args[:n_blk], args[n_blk : 2 * n_blk], args[2 * n_blk :],
        )

    def forward_chunks(
        self,
        input_ids: torch.Tensor,
        mode: str = "tpa_recurrent",
        block_ckpt_size: int = 4,
    ) -> torch.Tensor:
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
            M_tr = self.base_model.model.embed_write(x).transpose(-2, -1).contiguous()
            pos = torch.arange(t0, t1, device=device)[None].expand(B, W)
            cos, sin = rotary.table(pos, x.dtype)
            shift_valid = torch.ones((B, W), dtype=torch.bool, device=device)
            if c == 0:
                shift_valid[:, 0] = False

            if mode == "swa" or c == 0:
                k_glob_128, v_glob_128 = None, None
            elif mode == "tpa_recurrent":
                k_glob_128 = torch.cat(k_glob_chunks, dim=3)
                v_glob_128 = torch.cat(v_glob_chunks, dim=3)
            else:
                raise ValueError(f"Unsupported mode: {mode}")

            # 1. Trunk layers [0, n_trunk_layers)
            for s_l in range(0, self.n_trunk_layers, block_ckpt_size):
                e_l = min(s_l + block_ckpt_size, self.n_trunk_layers)
                pm_s = tuple(prev_m[s_l:e_l])
                pkl_s = tuple(prev_kl[s_l:e_l])
                pvl_s = tuple(prev_vl[s_l:e_l])
                if do_ckpt:
                    fn = functools.partial(self._ckpt_layer_block, s_l, e_l)
                    x, M_tr, nm, nkl, nvl = grad_checkpoint(
                        fn, x, M_tr, shift_valid, cos, sin, k_glob_128, v_glob_128,
                        *pm_s, *pkl_s, *pvl_s, use_reentrant=False,
                    )
                else:
                    x, M_tr, nm, nkl, nvl = self._run_layer_block(
                        s_l, e_l, x, M_tr, shift_valid, cos, sin, k_glob_128, v_glob_128, pm_s, pkl_s, pvl_s
                    )
                prev_m[s_l:e_l] = list(nm)
                prev_kl[s_l:e_l] = list(nkl)
                prev_vl[s_l:e_l] = list(nvl)

            # 2. Unified Global TPA KV Writer after trunk
            if mode == "tpa_recurrent" and c < n_chunks - 1:
                if do_ckpt:
                    new_kg, new_vg = grad_checkpoint(
                        self._tpa_fwd_fn, x, M_tr, cos, sin, use_reentrant=False
                    )
                else:
                    new_kg, new_vg = self._tpa_fwd_fn(x, M_tr, cos, sin)
                k_glob_chunks.append(new_kg)
                v_glob_chunks.append(new_vg)

            # 3. Coda layers [n_trunk_layers, n_layers)
            for s_l in range(self.n_trunk_layers, self.n_layers, block_ckpt_size):
                e_l = min(s_l + block_ckpt_size, self.n_layers)
                pm_s = tuple(prev_m[s_l:e_l])
                pkl_s = tuple(prev_kl[s_l:e_l])
                pvl_s = tuple(prev_vl[s_l:e_l])
                if do_ckpt:
                    fn = functools.partial(self._ckpt_layer_block, s_l, e_l)
                    x, M_tr, nm, nkl, nvl = grad_checkpoint(
                        fn, x, M_tr, shift_valid, cos, sin, k_glob_128, v_glob_128,
                        *pm_s, *pkl_s, *pvl_s, use_reentrant=False,
                    )
                else:
                    x, M_tr, nm, nkl, nvl = self._run_layer_block(
                        s_l, e_l, x, M_tr, shift_valid, cos, sin, k_glob_128, v_glob_128, pm_s, pkl_s, pvl_s
                    )
                prev_m[s_l:e_l] = list(nm)
                prev_kl[s_l:e_l] = list(nkl)
                prev_vl[s_l:e_l] = list(nvl)

            out_chunks.append(x)

        hidden = torch.cat(out_chunks, dim=1)
        return self.base_model.model.norm(hidden)

    def forward_loss(
        self,
        input_ids: torch.Tensor,
        mode: str = "tpa_recurrent",
        block_ckpt_size: int = 4,
        ce_slice_tokens: int = 512,
    ) -> torch.Tensor:
        hidden = self.forward_chunks(input_ids, mode=mode, block_ckpt_size=block_ckpt_size)
        lm_w = self.base_model.lm_head.weight
        return chunked_linear_cross_entropy(
            hidden, lm_w, input_ids, slice_tokens=ce_slice_tokens,
            use_ckpt=self.use_grad_checkpoint and self.training,
        )

    @torch.no_grad()
    def forward_per_pos_loss(
        self,
        input_ids: torch.Tensor,
        mode: str = "tpa_recurrent",
    ) -> torch.Tensor:
        hidden = self.forward_chunks(input_ids, mode=mode)
        B, T, D = hidden.shape
        lm_w = self.base_model.lm_head.weight
        out = torch.empty((B, T - 1), dtype=torch.float32, device=hidden.device)
        for s in range(0, T - 1, 256):
            e = min(s + 256, T - 1)
            logits = F.linear(hidden[:, s:e, :], lm_w).float()
            out[:, s:e] = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                input_ids[:, s + 1 : e + 1].reshape(-1),
                reduction="none",
            ).view(B, e - s)
        return out
