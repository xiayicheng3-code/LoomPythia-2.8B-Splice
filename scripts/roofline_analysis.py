"""Exact analytical kernel FLOPs, HBM traffic, and GPU roofline value model for Option C-2.

Workload: LoomPythia-2.8B + Block-Recurrent Unified TPA-KV (R_K=R_V=16, H_kv=8, W=128, T=2048),
100% Pure NTP (no teacher forward pass), unfrozen attention + MRead/MWrite + TPA writer (and full
backbone comparison), bf16 compute with per-chunk activation checkpointing.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path

import qualia


@dataclass(frozen=True)
class GPUSpec:
    name: str
    offer: str
    pricing: str
    price_per_hr: float
    vram_gb: float
    bf16_tflops: float      # dense BF16 Tensor Core peak TFLOPS
    hbm_gb_s: float         # sustained/peak memory bandwidth GB/s
    eff_compute: float = 0.72   # realistic GEMM efficiency on BF16 tensor cores
    eff_bw: float = 0.75        # realistic HBM streaming efficiency


GPUS = [
    GPUSpec("H100 80GB SXM (spot)", "h100x1-24c256g", "spot", 3.02, 80, 989.0, 3350.0),
    GPUSpec("H100 80GB PCIe (spot)", "h100x1-24c256g", "spot", 3.02, 80, 756.0, 2000.0),
    GPUSpec("H100 80GB SXM (resv)", "h100x1-24c256g", "reserved", 5.04, 80, 989.0, 3350.0),
    GPUSpec("RTX PRO 6000 96GB (spot)", "rtx_pro_6000x1-32c256g", "spot", 2.80, 96, 500.0, 1792.0),
    GPUSpec("RTX PRO 6000 Server (spot)", "rtx_pro_6000x1-32c256g", "spot", 2.80, 96, 500.0, 1597.0),
    GPUSpec("A100 80GB SXM (resv)", "a100x1-12c170g", "reserved", 2.87, 80, 312.0, 2039.0),
    GPUSpec("L4 24GB (resv)", "l4x1-8c32g", "reserved", 0.94, 24, 121.0, 300.0),
    GPUSpec("L4 24GB (spot)", "l4x1-8c32g", "spot", 0.70, 24, 121.0, 300.0),
]


def compute_model_workload(
    T: int = 2048,
    W: int = 128,
    B: int = 8,
    fused_kernels: bool = True,
    freeze_ffn: bool = True,
):
    """Return exact per-token FLOPs and HBM bytes (fwd + bwd + chunk-recompute)."""
    L = 32
    D = 2560
    n = 32
    d = 80
    r_dim = 20
    qk = d + r_dim  # 100
    d_k = 64
    d_r = 640
    H_kv = 8
    R = 16
    V = 50304
    d_ff_x = 7808
    d_ff_x_last = 9984
    d_ff_m = 2944

    # --- 1. Parameter counts per layer (l < 31) ---
    p_ffn_x = 2 * D * d_ff_x                 # 39.98M
    p_ffn_m = 2 * D * d_ff_m                 # 15.07M
    p_wo = D * D                             # 6.55M
    p_qk_rot = 2 * D * (n * r_dim)           # 3.28M
    p_ports_down = 3 * D * d_r               # 4.92M (W_r1, W_w1, ffn_W_w1)
    p_ports_up = 6 * d_r * (n * d_k)         # 7.86M (4x W_r2, W_w2, ffn_W_w2)
    p_gates = (10 * n + d_k) * D             # 0.98M
    p_layer_attn_loom = p_wo + p_qk_rot + p_ports_down + p_ports_up + p_gates  # 23.59M
    p_layer_ffn = p_ffn_x + p_ffn_m          # 55.05M
    p_layer_tot = p_layer_attn_loom + p_layer_ffn  # 78.64M

    # Last layer (no write_M, wider ffn_x)
    p_last_ffn = 2 * D * d_ff_x_last         # 51.12M
    p_last_attn = p_wo + p_qk_rot + D * d_r + 4 * d_r * (n * d_k) + (8 * n + d_k) * D  # 17.43M

    p_embed_write = D * (n * d) + D * d_r + d_r * (n * d_k) + D * n  # ~9.58M
    p_lm_head = D * V                        # 128.78M
    p_tpa = 24.92e6                          # LoomTPAGlobalKVWriter

    total_dense_params = 31 * p_layer_tot + (p_last_ffn + p_last_attn) + p_embed_write + p_lm_head + p_tpa
    attn_loom_params = 31 * p_layer_attn_loom + p_last_attn + p_embed_write + p_tpa  # ~783M
    ffn_params = 31 * p_layer_ffn + p_last_ffn + p_lm_head  # ~1.89B

    # --- 2. Forward FLOPs per token ---
    # Dense GEMMs: 2 * params per token
    flops_gemm_fwd = 2.0 * total_dense_params  # ~5.34 GFLOPs/tok

    # Loom MRead (4 arms) + MWrite (2 writes): per layer 6 * (2 * n * d_k * d)
    flops_loom_m_fwd = (31 * 6 + 1 * 4) * (2 * n * d_k * d)  # 62.26 MFLOPs/tok

    # Attention FLOPs (Local SWA-128: avg 128 keys; Global TPA: avg (T-W)/2 = 960 keys):
    # Each key: 2 * n * (qk + d) FLOPs (dot + weighted sum)
    avg_loc_k = W - 0.5
    avg_glob_k = (T - W) / 2.0  # 960 at T=2048
    flops_attn_fwd = L * (avg_loc_k + avg_glob_k) * 2 * n * (qk + d)  # 401.1 MFLOPs/tok

    # TPA expansion (a_k @ b_k, a_v @ b_v): 2 * R * L * H_kv * (qk + d)
    flops_tpa_exp_fwd = 2 * R * L * H_kv * (qk + d)  # 1.47 MFLOPs/tok

    # --- Backward + Recompute FLOP multipliers ---
    # With per-chunk activation checkpointing:
    # - Frozen layers (if freeze_ffn): fwd (1x) + recompute (1x) + dX only (1x) = 3x fwd FLOPs (skip dW!)
    # - Trainable layers: fwd (1x) + recompute (1x) + dX (1x) + dW (1x) = 4x fwd FLOPs
    if freeze_ffn:
        flops_gemm_tot = 3.0 * (2.0 * ffn_params) + 4.0 * (2.0 * attn_loom_params)
    else:
        flops_gemm_tot = 4.0 * flops_gemm_fwd
    flops_loom_m_tot = 4.0 * flops_loom_m_fwd
    flops_attn_tot = 4.0 * flops_attn_fwd  # FlashAttn / online-softmax bwd ~2.5x + 1x fwd + recompute
    flops_tot_per_tok = flops_gemm_tot + flops_loom_m_tot + flops_attn_tot + 4.0 * flops_tpa_exp_fwd

    # --- 3. HBM Bytes per token (the crucial bottleneck in chunked LoomPythia!) ---
    # 3a. Weight-loading bytes per token: EVERY chunk (B*W tokens) loads weights from HBM!
    # In fwd+recompute+bwd, frozen weights are read 3x (fwd, recompute, dX); trainable read 3x (fwd, recompute, dX) + dW writes tiny gradient
    toks_per_chunk = B * W
    weight_reads_per_chunk_bytes = 2.0 * (3.0 * total_dense_params)  # bf16 weights read 3x per chunk
    bytes_weights_per_tok = weight_reads_per_chunk_bytes / toks_per_chunk

    # 3b. Loom matrix memory M [d_k=64, d=80] = 5,120 bf16 = 10,240 bytes/tok/layer
    m_bytes = d_k * d * 2  # 10,240 B
    if fused_kernels:
        # Fused Triton Read (1 load M + write q,k,v,o ~ 2.2*m_bytes) + Fused Write (1 load + 1 store = 2*m_bytes)
        # Fwd + Recompute + Bwd (~3.5x fwd traffic)
        bytes_loom_m_per_tok = L * (4.2 * m_bytes) * 3.5
    else:
        # Unfused eager PyTorch: cat(M_prev) + shift + where + norm + 4x separate MRead + 2x MWrite (~18x m_bytes/layer)
        bytes_loom_m_per_tok = L * (18.0 * m_bytes) * 3.5

    # 3c. Attention HBM bytes per token
    if fused_kernels:
        # FlashAttention / fused online softmax: only reads Q, K_loc, V_loc, K_glob(4:1 GQA), V_glob(4:1 GQA) + writes O
        # Per chunk (B*W queries), reads global KV (avg 960 tokens * H_kv=8 * 180 * 2B = 2.76 MB / B*W? No, global KV is per-sequence, read ONCE per chunk!)
        # For 1 chunk of W=128 tokens, reads avg 960 global KV tokens of size H_kv*(qk+d)*2 = 2,880 B -> 2.76 MB / 128 = 21.6 KB/tok/layer!
        # Local KV: 2W tokens * n*(qk+d)*2 / W = 2 * 32 * 180 * 2 = 23.0 KB/tok/layer
        # Q + O: 2 * 32 * 180 * 2 = 23.0 KB/tok/layer
        bytes_attn_fwd_layer = (avg_glob_k / W) * H_kv * (qk + d) * 2 + 4 * n * (qk + d) * 2
        bytes_attn_per_tok = L * bytes_attn_fwd_layer * 3.5
    else:
        # Eager FP32 logits materialization: [n, W, 2W + T_past] * 4B read/written ~5x (matmul, mask, lse, softmax, mask, matmul)
        bytes_logits_layer = n * (2 * W + avg_glob_k) * 4 * 5  # ~700 KB/tok/layer!
        bytes_attn_per_tok = L * bytes_logits_layer * 3.0

    # 3d. Residual/FFN activation streaming (LN, GELU, intermediates)
    if fused_kernels:
        # torch.compile fuses LN + bias + GELU; main traffic is FFN hidden [d_ff_x + d_ff_m]
        bytes_act_per_tok = L * (2 * (d_ff_x + d_ff_m) * 2 + 8 * D * 2) * 3.0
    else:
        bytes_act_per_tok = L * (6 * (d_ff_x + d_ff_m) * 2 + 20 * D * 2) * 3.0

    # 3e. Chunked lm_head logits (W=128) vs full FP32 logits
    bytes_lm_per_tok = (V * 4 * 3.0) if not fused_kernels else (V * 2 * 2.5)

    bytes_tot_per_tok = (
        bytes_weights_per_tok
        + bytes_loom_m_per_tok
        + bytes_attn_per_tok
        + bytes_act_per_tok
        + bytes_lm_per_tok
    )

    # Peak VRAM estimate (GB) at batch size B, T=2048
    # Weights (bf16: 5.6 GB) + trainable FP32 master + AdamW (12 bytes/trainable param) + Global KV buffer + 1 chunk activations
    trainable_p = attn_loom_params if freeze_ffn else total_dense_params
    vram_weights_opt_gb = (total_dense_params * 2 + trainable_p * 12) / 1e9
    vram_glob_kv_gb = (B * L * H_kv * T * (qk + d) * 2) / 1e9  # bf16 global KV buffer
    vram_chunk_act_gb = (B * W * L * (D + d_k * d) * 2 * 2.5) / 1e9  # checkpointed chunk boundaries + 1 block live
    vram_logits_gb = (B * (W if fused_kernels else T) * V * 4) / 1e9
    peak_vram_gb = vram_weights_opt_gb + vram_glob_kv_gb + vram_chunk_act_gb + vram_logits_gb + 2.0  # +2GB workspace

    return {
        "B": B,
        "T": T,
        "W": W,
        "fused_kernels": fused_kernels,
        "freeze_ffn": freeze_ffn,
        "flops_tot_gflop_per_tok": flops_tot_per_tok / 1e9,
        "flops_gemm_pct": 100.0 * flops_gemm_tot / flops_tot_per_tok,
        "flops_attn_pct": 100.0 * flops_attn_tot / flops_tot_per_tok,
        "flops_loom_m_pct": 100.0 * flops_loom_m_tot / flops_tot_per_tok,
        "bytes_tot_mb_per_tok": bytes_tot_per_tok / 1e6,
        "bytes_weights_mb": bytes_weights_per_tok / 1e6,
        "bytes_loom_m_mb": bytes_loom_m_per_tok / 1e6,
        "bytes_attn_mb": bytes_attn_per_tok / 1e6,
        "bytes_act_mb": bytes_act_per_tok / 1e6,
        "arith_intensity_flops_per_byte": flops_tot_per_tok / bytes_tot_per_tok,
        "peak_vram_gb": peak_vram_gb,
        "trainable_params_m": trainable_p / 1e6,
    }


async def main():
    print("=== WORKLOAD KERNEL MATH (T=2048, W=128, Pure NTP, Unfrozen Attn+Loom+TPA = 783M trainable) ===")
    for fused in (False, True):
        for B in (2, 8, 16):
            w = compute_model_workload(T=2048, W=128, B=B, fused_kernels=fused, freeze_ffn=True)
            tag = "FUSED  " if fused else "UNFUSED"
            print(
                f"{tag} B={B:2d} | FLOPs={w['flops_tot_gflop_per_tok']:.2f} GF/tok | "
                f"HBM={w['bytes_tot_mb_per_tok']:.2f} MB/tok (W={w['bytes_weights_mb']:.2f}, M={w['bytes_loom_m_mb']:.2f}, "
                f"Attn={w['bytes_attn_mb']:.2f}, Act={w['bytes_act_mb']:.2f}) | "
                f"AI={w['arith_intensity_flops_per_byte']:6.1f} F/B | VRAM~{w['peak_vram_gb']:.1f} GB"
            )

    print("\n=== GPU ROOFLINE VALUE TABLE (FUSED KERNELS, T=2048, W=128, Optimal B Fitting VRAM) ===")
    rows = []
    for gpu in GPUS:
        # Pick largest batch size in [16, 8, 4, 2] that fits comfortably in VRAM
        chosen_w = None
        for B_cand in (16, 8, 4, 2):
            w = compute_model_workload(T=2048, W=128, B=B_cand, fused_kernels=True, freeze_ffn=True)
            if w["peak_vram_gb"] <= gpu.vram_gb * 0.90:
                chosen_w = w
                break
        if chosen_w is None:
            continue

        # Roofline time per token: max(compute_time, hbm_time) + tiny launch overhead
        t_compute = chosen_w["flops_tot_gflop_per_tok"] / (gpu.bf16_tflops * 1e3 * gpu.eff_compute)  # sec/tok
        t_hbm = chosen_w["bytes_tot_mb_per_tok"] / (gpu.hbm_gb_s * 1e3 * gpu.eff_bw)               # sec/tok
        # Smooth roofline sum (real GPUs overlap ~70% of compute & memory)
        t_tok = max(t_compute, t_hbm) + 0.15 * min(t_compute, t_hbm)
        tok_per_s = 1.0 / t_tok
        # Standard 6*N*T MFU (without counting activation recompute as useful FLOPs)
        useful_flops_per_tok = 6.0 * 2.78e9
        mfu_pct = 100.0 * (useful_flops_per_tok * tok_per_s) / (gpu.bf16_tflops * 1e12)
        bottleneck = "HBM-bound" if t_hbm > t_compute else "Compute-bound"
        ridge = (gpu.bf16_tflops * 1e3 * gpu.eff_compute) / (gpu.hbm_gb_s * 1e3 * gpu.eff_bw)
        tok_per_dollar_m = (tok_per_s * 3600.0 / gpu.price_per_hr) / 1e6
        cost_20m = 20.0 / tok_per_dollar_m
        hrs_20m = (20e6 / tok_per_s) / 3600.0

        row = {
            "gpu": gpu.name,
            "pricing": gpu.pricing,
            "price_per_hr": gpu.price_per_hr,
            "vram_gb": gpu.vram_gb,
            "bf16_tflops": gpu.bf16_tflops,
            "hbm_gb_s": gpu.hbm_gb_s,
            "batch_size": chosen_w["B"],
            "peak_vram_gb": round(chosen_w["peak_vram_gb"], 1),
            "ridge_flops_per_byte": round(ridge, 1),
            "workload_ai": round(chosen_w["arith_intensity_flops_per_byte"], 1),
            "bottleneck": bottleneck,
            "pred_tok_per_s": round(tok_per_s, 0),
            "pred_mfu_pct": round(mfu_pct, 1),
            "m_tok_per_dollar": round(tok_per_dollar_m, 2),
            "cost_for_20m_tok_usd": round(cost_20m, 2),
            "hrs_for_20m_tok": round(hrs_20m, 2),
        }
        rows.append(row)
        print(
            f"{gpu.name:28s} | ${gpu.price_per_hr:4.2f}/hr | B={chosen_w['B']:2d} | {bottleneck:13s} | "
            f"{tok_per_s:6.0f} tok/s | MFU={mfu_pct:4.1f}% | {tok_per_dollar_m:5.2f} Mtok/$ | "
            f"20M tok: ${cost_20m:5.2f} ({hrs_20m:.2f}h)"
        )

    tbl = qualia.table(
        "loompythia_gpu_roofline",
        title="Analytical roofline and cost-efficiency across GPUs for Option C-2 (T=2048)",
        replace_own=True,
    )
    receipt = await tbl.write(rows, row_ids=[f"{r['gpu']}_{r['pricing']}" for r in rows])
    await tbl.flush()
    Path("preflight/artifacts/roofline_analysis.json").write_text(json.dumps({"table_id": receipt["table_id"], "rows": rows}, indent=2))
    print("\nSaved roofline table_id =", receipt["table_id"])


if __name__ == "__main__":
    asyncio.run(main())
