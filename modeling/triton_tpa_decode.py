"""Fused Triton Split-K Tensor-Core SRAM FlashDecoding kernel for Block-Recurrent Unified TPA-KV.

Computes exact 4:1 GQA global attention for single-token decode (`T_q = 1`) directly
from compact rank-16 TPA factors `(A_K, B_K, A_V, B_V)` with ZERO HBM materialization
of `[B, H_kv, T_glob, D]`:

  - Each Split-K CTA processes ALL `H_kv = 8` GQA groups simultaneously over its token slice
    `[t_start, t_end)`, so shared `B_K [T, R=16, D_QK=100]` and `B_V [T, R=16, D_V=80]` are
    loaded from HBM **ONCE** across all 8 groups (8x less HBM traffic than 1-group-per-CTA!).
  - Key & Value reconstruction `K_t = A_K[t] @ B_K[t]` (`[8,16] @ [16,100]`) and
    `V_t = A_V[t] @ B_V[t]` (`[8,16] @ [16,80]`) run directly on BF16/FP16 Tensor Cores
    (`tl.dot`) strictly inside SRAM/registers with software-pipelined async loads.
  - Stage-2 reduction merges Split-K partials with exact FP32 online-softmax logsumexp
    and returns `(out_glob, lse_glob)` for lossless merging with Local SWA-128.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def can_use_triton_tpa_decode(q: torch.Tensor, a_k: torch.Tensor) -> bool:
    return (
        HAS_TRITON
        and q.is_cuda
        and a_k.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and a_k.dtype == q.dtype
    )


if HAS_TRITON:

    @triton.jit
    def _tpa_gqa_decode_allgroups_splitk_kernel(
        Q_ptr,
        sq_b, sq_h, sq_g, sq_d,
        AK_ptr,
        sak_b, sak_t, sak_h, sak_r,
        BK_ptr,
        sbk_b, sbk_t, sbk_r, sbk_d,
        AV_ptr,
        sav_b, sav_t, sav_h, sav_r,
        BV_ptr,
        sbv_b, sbv_t, sbv_r, sbv_d,
        POUT_ptr,
        spo_b, spo_s, spo_h, spo_g, spo_d,
        PLSE_ptr,
        spl_b, spl_s, spl_h, spl_g,
        T_glob,
        H_kv: tl.constexpr,
        H_P: tl.constexpr,
        R: tl.constexpr,
        D_QK: tl.constexpr,
        D_QK_P: tl.constexpr,
        D_V: tl.constexpr,
        D_V_P: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        """All-8-groups-per-CTA Split-K Tensor-Core kernel (G = 4 query heads per KV group).

        Loads shared B_K, B_V ONCE per token across all 8 KV groups and reconstructs
        K_t = A_K[t] @ B_K[t] and V_t = A_V[t] @ B_V[t] on Tensor Cores inside registers.
        """
        b = tl.program_id(0)
        split_id = tl.program_id(1)

        tokens_per_split = tl.cdiv(T_glob, NUM_SPLITS)
        t_start = split_id * tokens_per_split
        t_end = tl.minimum(t_start + tokens_per_split, T_glob)

        h_offs = tl.arange(0, H_P)
        h_mask = h_offs < H_kv
        r_offs = tl.arange(0, R)
        dqk_offs = tl.arange(0, D_QK_P)
        dqk_mask = dqk_offs < D_QK
        dv_offs = tl.arange(0, D_V_P)
        dv_mask = dv_offs < D_V

        if t_start >= t_end:
            for g_idx in tl.static_range(4):
                tl.store(
                    PLSE_ptr + b * spl_b + split_id * spl_s + h_offs * spl_h + g_idx * spl_g,
                    tl.full((H_P,), -1e30, tl.float32),
                    mask=h_mask,
                )
                tl.store(
                    POUT_ptr + b * spo_b + split_id * spo_s + h_offs[:, None] * spo_h + g_idx * spo_g + dv_offs[None, :] * spo_d,
                    tl.zeros((H_P, D_V_P), tl.float32),
                    mask=h_mask[:, None] & dv_mask[None, :],
                )
            return

        # Load all 4 query heads per KV group into registers: each q_g is [H_P=16, D_QK_P=128] FP32
        q_base = Q_ptr + b * sq_b + h_offs[:, None] * sq_h + dqk_offs[None, :] * sq_d
        q_mask = h_mask[:, None] & dqk_mask[None, :]
        q0 = tl.load(q_base + 0 * sq_g, mask=q_mask, other=0.0).to(tl.float32)
        q1 = tl.load(q_base + 1 * sq_g, mask=q_mask, other=0.0).to(tl.float32)
        q2 = tl.load(q_base + 2 * sq_g, mask=q_mask, other=0.0).to(tl.float32)
        q3 = tl.load(q_base + 3 * sq_g, mask=q_mask, other=0.0).to(tl.float32)

        m0 = tl.full((H_P,), -1e30, tl.float32)
        m1 = tl.full((H_P,), -1e30, tl.float32)
        m2 = tl.full((H_P,), -1e30, tl.float32)
        m3 = tl.full((H_P,), -1e30, tl.float32)
        l0 = tl.zeros((H_P,), tl.float32)
        l1 = tl.zeros((H_P,), tl.float32)
        l2 = tl.zeros((H_P,), tl.float32)
        l3 = tl.zeros((H_P,), tl.float32)
        acc0 = tl.zeros((H_P, D_V_P), tl.float32)
        acc1 = tl.zeros((H_P, D_V_P), tl.float32)
        acc2 = tl.zeros((H_P, D_V_P), tl.float32)
        acc3 = tl.zeros((H_P, D_V_P), tl.float32)

        ak_base = AK_ptr + b * sak_b + h_offs[:, None] * sak_h + r_offs[None, :] * sak_r
        bk_base = BK_ptr + b * sbk_b + r_offs[:, None] * sbk_r + dqk_offs[None, :] * sbk_d
        av_base = AV_ptr + b * sav_b + h_offs[:, None] * sav_h + r_offs[None, :] * sav_r
        bv_base = BV_ptr + b * sbv_b + r_offs[:, None] * sbv_r + dv_offs[None, :] * sbv_d

        ak_mask = h_mask[:, None]
        bk_mask = dqk_mask[None, :]
        bv_mask = dv_mask[None, :]

        for t in range(t_start, t_end):
            # 1. Single coalesced load of A_K[t] [8->16, 16] and shared B_K[t] [16, 100->128]
            ak_t = tl.load(ak_base + t * sak_t, mask=ak_mask, other=0.0)
            bk_t = tl.load(bk_base + t * sbk_t, mask=bk_mask, other=0.0)
            # Tensor-Core reconstruction of ALL 8 GQA keys K[t, 0..7, :] in ONE tl.dot!
            k_t = tl.dot(ak_t, bk_t, out_dtype=tl.float32)  # [16, 128]

            # 2. Exact dot products for all 4 query heads in each of the 8 groups
            s0 = tl.sum(q0 * k_t, axis=1)
            s1 = tl.sum(q1 * k_t, axis=1)
            s2 = tl.sum(q2 * k_t, axis=1)
            s3 = tl.sum(q3 * k_t, axis=1)

            # 3. Online-softmax update in FP32
            mn0 = tl.maximum(m0, s0); a0 = tl.exp(m0 - mn0); p0 = tl.exp(s0 - mn0); l0 = l0 * a0 + p0; m0 = mn0
            mn1 = tl.maximum(m1, s1); a1 = tl.exp(m1 - mn1); p1 = tl.exp(s1 - mn1); l1 = l1 * a1 + p1; m1 = mn1
            mn2 = tl.maximum(m2, s2); a2 = tl.exp(m2 - mn2); p2 = tl.exp(s2 - mn2); l2 = l2 * a2 + p2; m2 = mn2
            mn3 = tl.maximum(m3, s3); a3 = tl.exp(m3 - mn3); p3 = tl.exp(s3 - mn3); l3 = l3 * a3 + p3; m3 = mn3

            # 4. Single coalesced load of A_V[t] [8->16, 16] and shared B_V[t] [16, 80->128]
            av_t = tl.load(av_base + t * sav_t, mask=ak_mask, other=0.0)
            bv_t = tl.load(bv_base + t * sbv_t, mask=bv_mask, other=0.0)
            # Tensor-Core reconstruction of ALL 8 GQA values V[t, 0..7, :] in ONE tl.dot!
            v_t = tl.dot(av_t, bv_t, out_dtype=tl.float32)  # [16, 128]

            # 5. Accumulate weighted V in registers
            acc0 = acc0 * a0[:, None] + p0[:, None] * v_t
            acc1 = acc1 * a1[:, None] + p1[:, None] * v_t
            acc2 = acc2 * a2[:, None] + p2[:, None] * v_t
            acc3 = acc3 * a3[:, None] + p3[:, None] * v_t

        # Normalize partials and store
        plse_base = PLSE_ptr + b * spl_b + split_id * spl_s + h_offs * spl_h
        pout_base = POUT_ptr + b * spo_b + split_id * spo_s + h_offs[:, None] * spo_h + dv_offs[None, :] * spo_d
        out_mask = h_mask[:, None] & dv_mask[None, :]

        tl.store(plse_base + 0 * spl_g, m0 + tl.log(tl.maximum(l0, 1e-30)), mask=h_mask)
        tl.store(plse_base + 1 * spl_g, m1 + tl.log(tl.maximum(l1, 1e-30)), mask=h_mask)
        tl.store(plse_base + 2 * spl_g, m2 + tl.log(tl.maximum(l2, 1e-30)), mask=h_mask)
        tl.store(plse_base + 3 * spl_g, m3 + tl.log(tl.maximum(l3, 1e-30)), mask=h_mask)

        tl.store(pout_base + 0 * spo_g, acc0 / tl.maximum(l0, 1e-30)[:, None], mask=out_mask)
        tl.store(pout_base + 1 * spo_g, acc1 / tl.maximum(l1, 1e-30)[:, None], mask=out_mask)
        tl.store(pout_base + 2 * spo_g, acc2 / tl.maximum(l2, 1e-30)[:, None], mask=out_mask)
        tl.store(pout_base + 3 * spo_g, acc3 / tl.maximum(l3, 1e-30)[:, None], mask=out_mask)


    @triton.jit
    def _tpa_gqa_decode_reduce_kernel(
        POUT_ptr,
        spo_b, spo_s, spo_h, spo_g, spo_d,
        PLSE_ptr,
        spl_b, spl_s, spl_h, spl_g,
        OUT_ptr,
        so_b, so_h, so_g, so_d,
        LSE_ptr,
        sl_b, sl_h, sl_g,
        H_kv: tl.constexpr,
        G: tl.constexpr,
        G_P: tl.constexpr,
        D_V: tl.constexpr,
        D_V_P: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        NUM_SPLITS_P: tl.constexpr,
    ):
        """Stage-2 reduction across NUM_SPLITS using exact FP32 online-softmax logsumexp merge."""
        bh = tl.program_id(0)
        b = bh // H_kv
        h = bh % H_kv

        s_offs = tl.arange(0, NUM_SPLITS_P)
        s_mask = s_offs < NUM_SPLITS
        g_offs = tl.arange(0, G_P)
        g_mask = g_offs < G
        dv_offs = tl.arange(0, D_V_P)
        dv_mask = dv_offs < D_V

        lse_ptrs = (
            PLSE_ptr + b * spl_b + h * spl_h
            + s_offs[:, None] * spl_s + g_offs[None, :] * spl_g
        )
        lse_s = tl.load(lse_ptrs, mask=s_mask[:, None] & g_mask[None, :], other=-1e30)
        lse_s = tl.where(s_mask[:, None] & g_mask[None, :], lse_s, -1e30)

        m_max = tl.max(lse_s, axis=0)
        w_s = tl.where(s_mask[:, None] & (lse_s > -1e29), tl.exp(lse_s - m_max[None, :]), 0.0)
        w_sum = tl.sum(w_s, axis=0)
        lse_final = tl.where(w_sum > 0.0, m_max + tl.log(tl.where(w_sum > 0.0, w_sum, 1.0)), -1e30)

        out_acc = tl.zeros((G_P, D_V_P), tl.float32)
        for s in range(NUM_SPLITS):
            lse_row = tl.load(
                PLSE_ptr + b * spl_b + s * spl_s + h * spl_h + g_offs * spl_g,
                mask=g_mask,
                other=-1e30,
            )
            w_row = tl.where(lse_row > -1e29, tl.exp(lse_row - lse_final), 0.0)
            po = tl.load(
                POUT_ptr + b * spo_b + s * spo_s + h * spo_h
                + g_offs[:, None] * spo_g + dv_offs[None, :] * spo_d,
                mask=g_mask[:, None] & dv_mask[None, :],
                other=0.0,
            )
            out_acc += w_row[:, None] * po

        tl.store(LSE_ptr + b * sl_b + h * sl_h + g_offs * sl_g, lse_final, mask=g_mask)
        tl.store(
            OUT_ptr + b * so_b + h * so_h + g_offs[:, None] * so_g + dv_offs[None, :] * so_d,
            out_acc,
            mask=g_mask[:, None] & dv_mask[None, :],
        )


def _next_pow2(x: int) -> int:
    return 1 << (x - 1).bit_length() if x > 1 else 1


def triton_tpa_gqa_decode(
    q_g: torch.Tensor,
    a_k_l: torch.Tensor,
    b_k: torch.Tensor,
    a_v_l: torch.Tensor,
    b_v: torch.Tensor,
    num_splits: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused All-Groups Tensor-Core SRAM 4:1 GQA global decode (`T_q = 1`, zero HBM K/V materialization).

    Args:
      q_g:   [B, H_kv, G=4, D_QK] (bf16/fp16, already scaled by 1/sqrt(D_QK))
      a_k_l: [B, T_glob, H_kv, R] (bf16/fp16) — or [B, H_kv, T_glob, R] (auto-adapted via strides!)
      b_k:   [B, T_glob, R, D_QK] (bf16/fp16, shared across all groups and layers)
      a_v_l: [B, T_glob, H_kv, R] (bf16/fp16) — or [B, H_kv, T_glob, R]
      b_v:   [B, T_glob, R, D_V]  (bf16/fp16, shared across all groups and layers)
      num_splits: optional Split-K factor (0 = automatic based on T_glob & B)

    Returns:
      out_glob: [B, H_kv, G, D_V] (fp32)
      lse_glob: [B, H_kv, G] (fp32)
    """
    assert HAS_TRITON, "Triton is required for triton_tpa_gqa_decode"
    B, H_kv, G, D_QK = q_g.shape
    assert G == 4, f"All-groups Tensor-Core decode currently specialized for 4:1 GQA (G=4), got G={G}"
    T_glob = b_k.shape[1]
    R = b_k.shape[2]
    D_V = b_v.shape[3]

    # Accept either [B, T_glob, H_kv, R] (optimal coalesced) or [B, H_kv, T_glob, R] (transposed view)
    if a_k_l.shape == (B, H_kv, T_glob, R):
        a_k_l = a_k_l.transpose(1, 2)
        a_v_l = a_v_l.transpose(1, 2)
    assert a_k_l.shape == (B, T_glob, H_kv, R), f"Unexpected a_k_l shape: {a_k_l.shape}"
    assert a_v_l.shape == (B, T_glob, H_kv, R), f"Unexpected a_v_l shape: {a_v_l.shape}"

    if num_splits <= 0:
        # Target ~128 CTAs across SMs even at B=1 (e.g. 64-128 splits for B=1, 16-32 splits for B=8)
        target_splits = max(1, 128 // max(1, B))
        max_useful = max(1, math.ceil(T_glob / 16))
        num_splits = min(target_splits, max_useful, 128)
        num_splits = max(1, 1 << (num_splits.bit_length() - 1))

    H_P = max(16, _next_pow2(H_kv))
    G_P = max(16, _next_pow2(G))
    D_QK_P = _next_pow2(D_QK)
    D_V_P = _next_pow2(D_V)
    NUM_SPLITS_P = max(16, _next_pow2(num_splits))

    q_c = q_g.contiguous() if q_g.stride(-1) != 1 else q_g
    ak_c = a_k_l if a_k_l.stride(-1) == 1 else a_k_l.contiguous()
    bk_c = b_k if b_k.stride(-1) == 1 else b_k.contiguous()
    av_c = a_v_l if a_v_l.stride(-1) == 1 else a_v_l.contiguous()
    bv_c = b_v if b_v.stride(-1) == 1 else b_v.contiguous()

    pout = torch.empty((B, num_splits, H_kv, G, D_V), device=q_g.device, dtype=torch.float32)
    plse = torch.empty((B, num_splits, H_kv, G), device=q_g.device, dtype=torch.float32)

    _tpa_gqa_decode_allgroups_splitk_kernel[(B, num_splits)](
        q_c, q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
        ak_c, ak_c.stride(0), ak_c.stride(1), ak_c.stride(2), ak_c.stride(3),
        bk_c, bk_c.stride(0), bk_c.stride(1), bk_c.stride(2), bk_c.stride(3),
        av_c, av_c.stride(0), av_c.stride(1), av_c.stride(2), av_c.stride(3),
        bv_c, bv_c.stride(0), bv_c.stride(1), bv_c.stride(2), bv_c.stride(3),
        pout, pout.stride(0), pout.stride(1), pout.stride(2), pout.stride(3), pout.stride(4),
        plse, plse.stride(0), plse.stride(1), plse.stride(2), plse.stride(3),
        T_glob,
        H_kv=H_kv,
        H_P=H_P,
        R=R,
        D_QK=D_QK,
        D_QK_P=D_QK_P,
        D_V=D_V,
        D_V_P=D_V_P,
        NUM_SPLITS=num_splits,
        num_warps=4,
        num_stages=3,
    )

    if num_splits == 1:
        return pout[:, 0], plse[:, 0]

    out = torch.empty((B, H_kv, G, D_V), device=q_g.device, dtype=torch.float32)
    lse = torch.empty((B, H_kv, G), device=q_g.device, dtype=torch.float32)

    _tpa_gqa_decode_reduce_kernel[(B * H_kv,)](
        pout, pout.stride(0), pout.stride(1), pout.stride(2), pout.stride(3), pout.stride(4),
        plse, plse.stride(0), plse.stride(1), plse.stride(2), plse.stride(3),
        out, out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        lse, lse.stride(0), lse.stride(1), lse.stride(2),
        H_kv=H_kv,
        G=G,
        G_P=G_P,
        D_V=D_V,
        D_V_P=D_V_P,
        NUM_SPLITS=num_splits,
        NUM_SPLITS_P=NUM_SPLITS_P,
        num_warps=4,
    )
    return out, lse
