"""Correctness gate + CUDA latency benchmark for fused Triton Split-K SRAM TPA decode kernel.

Compares (across T_glob in {512, 1024, 2048, 4096, 8192}, B=1 and B=8, 32 layers):
  1. Fused Triton Split-K SRAM GQA decode (16.65x VRAM compression, zero HBM KV materialization)
  2. Unfused PyTorch factors decode (16.65x VRAM compression, materializes K/V to HBM)
  3. Pre-expanded 4:1 GQA Flash/SDPA decode (4.00x VRAM compression)
  4. Full 32-head MHA SDPA baseline (1.00x VRAM)
Plus full 32-layer LoomPythia-2.8B-TPA end-to-end decode parity check (Triton ON vs OFF).
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
RELEASE_DIR = ROOT / "release" / "LoomPythia-2.8B-Splice"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(RELEASE_DIR))

import qualia
from triton_tpa_decode import triton_tpa_gqa_decode


def ref_gqa_from_factors(q_g, ak_l, bk, av_l, bv):
    """Exact FP32 reference."""
    kl = torch.einsum("bhtr,btrd->bhtd", ak_l.float(), bk.float())
    vl = torch.einsum("bhtr,btrd->bhtd", av_l.float(), bv.float())
    logits = torch.einsum("bhgd,bhtd->bhgt", q_g.float(), kl)
    lse = torch.logsumexp(logits, dim=-1)
    p = torch.softmax(logits, dim=-1)
    out = torch.einsum("bhgt,bhtd->bhgd", p, vl)
    return out, lse


def unfused_pt_factors_bf16(q_g, ak_l, bk, av_l, bv):
    kl = torch.einsum("bhtr,btrd->bhtd", ak_l, bk)
    vl = torch.einsum("bhtr,btrd->bhtd", av_l, bv)
    logits = torch.einsum("bhgd,bhtd->bhgt", q_g.float(), kl.float())
    lse = torch.logsumexp(logits, dim=-1)
    p = torch.softmax(logits, dim=-1)
    out = torch.einsum("bhgt,bhtd->bhgd", p, vl.float())
    return out, lse


def expanded_gqa_sdpa(q_h, kl, vl):
    # q_h: [B, 32, 1, 100], kl: [B, 8, T, 100], vl: [B, 8, T, 80]
    B, H, _, D_qk = q_h.shape
    G = kl.shape[1]
    g = H // G
    qg = q_h.view(B, G, g, 1, D_qk).float()
    logits = torch.einsum("bgsqd,bgtd->bgsqt", qg, kl.float())
    p = torch.softmax(logits, dim=-1)
    return torch.einsum("bgsqt,bgtd->bgsqd", p, vl.float())


def expanded_gqa_flash_pad128(q_128, kl_128, vl_128):
    # Native PyTorch Flash/cuDNN GQA SDPA (enable_gqa=True)
    return F.scaled_dot_product_attention(q_128, kl_128, vl_128, scale=1.0, enable_gqa=True)


def full_mha_flash_pad128(q_128, kmha_128, vmha_128):
    return F.scaled_dot_product_attention(q_128, kmha_128, vmha_128, scale=1.0)


def bench_ms(fn, n_warmup=15, n_iters=60):
    for _ in range(n_warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_iters * 1000.0


async def main():
    assert torch.cuda.is_available(), "CUDA GPU required to benchmark Triton decode kernel"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Fused Triton Split-K SRAM TPA Decode Benchmark on {gpu_name} ===", flush=True)

    H, H_kv, G, R, D_QK, D_V, L = 32, 8, 4, 16, 100, 80, 32
    rows = []

    for B in (1, 8):
        for T_glob in (512, 1024, 2048, 4096, 8192):
            torch.manual_seed(0)
            q_g = (torch.randn(B, H_kv, G, D_QK, device="cuda", dtype=torch.bfloat16) / math.sqrt(D_QK))
            ak_l = torch.randn(B, T_glob, H_kv, R, device="cuda", dtype=torch.bfloat16)
            bk = torch.randn(B, T_glob, R, D_QK, device="cuda", dtype=torch.bfloat16)
            av_l = torch.randn(B, T_glob, H_kv, R, device="cuda", dtype=torch.bfloat16)
            bv = torch.randn(B, T_glob, R, D_V, device="cuda", dtype=torch.bfloat16)

            # 1. Exact correctness gate vs FP32 reference!
            out_ref, lse_ref = ref_gqa_from_factors(q_g, ak_l.transpose(1, 2), bk, av_l.transpose(1, 2), bv)
            out_tri, lse_tri = triton_tpa_gqa_decode(q_g, ak_l, bk, av_l, bv)
            max_dout = (out_tri - out_ref).abs().max().item()
            max_dlse = (lse_tri - lse_ref).abs().max().item()
            cos_out = F.cosine_similarity(out_tri.flatten(), out_ref.flatten(), dim=0).item()
            assert cos_out > 0.9999 and max_dlse < 0.05, f"Parity fail at B={B} T={T_glob}: cos={cos_out} dlse={max_dlse}"

            # Pre-expanded GQA & Full MHA tensors for fair SDPA comparison
            kl = torch.einsum("bthr,btrd->bhtd", ak_l, bk).contiguous()
            vl = torch.einsum("bthr,btrd->bhtd", av_l, bv).contiguous()
            q_128 = F.pad(q_g.reshape(B, H, 1, D_QK), (0, 128 - D_QK)).contiguous()
            kl_128 = F.pad(kl, (0, 128 - D_QK)).contiguous()
            vl_128 = F.pad(vl, (0, 128 - D_V)).contiguous()
            kmha_128 = kl_128.repeat_interleave(G, dim=1).contiguous()
            vmha_128 = vl_128.repeat_interleave(G, dim=1).contiguous()

            ak_ref_layout = ak_l.transpose(1, 2).contiguous()
            av_ref_layout = av_l.transpose(1, 2).contiguous()
            ms_tri = bench_ms(lambda: triton_tpa_gqa_decode(q_g, ak_l, bk, av_l, bv))
            ms_unf = bench_ms(lambda: unfused_pt_factors_bf16(q_g, ak_ref_layout, bk, av_ref_layout, bv))
            ms_gqa_sdpa = bench_ms(lambda: expanded_gqa_flash_pad128(q_128, kl_128, vl_128))
            ms_mha_sdpa = bench_ms(lambda: full_mha_flash_pad128(q_128, kmha_128, vmha_128))

            print(
                f"B={B:2d} T={T_glob:4d} | parity cos={cos_out:.6f} dLSE={max_dlse:.4f} | "
                f"Triton-SRAM(16.65x)={ms_tri:.3f} ms | Unfused-PT(16.65x)={ms_unf:.3f} ms ({ms_unf/ms_tri:.2f}x) | "
                f"GQA-SDPA(4x)={ms_gqa_sdpa:.3f} ms | Full-MHA(1x)={ms_mha_sdpa:.3f} ms",
                flush=True,
            )
            rows.append({
                "gpu": gpu_name,
                "batch_size": B,
                "t_glob": T_glob,
                "triton_sram_ms": round(ms_tri, 4),
                "unfused_factors_ms": round(ms_unf, 4),
                "expanded_gqa_sdpa_ms": round(ms_gqa_sdpa, 4),
                "full_mha_sdpa_ms": round(ms_mha_sdpa, 4),
                "speedup_vs_unfused": round(ms_unf / ms_tri, 2),
                "speedup_vs_mha": round(ms_mha_sdpa / ms_tri, 2),
                "parity_cos": round(cos_out, 6),
                "max_dlse": round(max_dlse, 5),
            })

    # End-to-end 32-layer LoomPythia-2.8B-TPA parity check (Triton decode ON vs OFF)
    print("\n=== Full 32-Layer LoomPythia-2.8B-TPA End-to-End CUDA Decode Parity ===", flush=True)
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        RELEASE_DIR, trust_remote_code=True, dtype=torch.bfloat16
    ).cuda().eval()
    ids = torch.randint(10, 40000, (1, 260), device="cuda")
    with torch.no_grad():
        c_tri = model.create_cache(store_mode="factors", use_triton_decode=True)
        c_ref = model.create_cache(store_mode="factors", use_triton_decode=False)
        r_tri = model(input_ids=ids[:, :256], use_cache=True, cache=c_tri)
        r_ref = model(input_ids=ids[:, :256], use_cache=True, cache=c_ref)
        l_tri, l_ref = [], []
        for p in range(256, 260):
            r_tri = model(input_ids=ids[:, p : p + 1], use_cache=True, cache=r_tri.past_key_values)
            r_ref = model(input_ids=ids[:, p : p + 1], use_cache=True, cache=r_ref.past_key_values)
            l_tri.append(r_tri.logits)
            l_ref.append(r_ref.logits)
        lt = torch.cat(l_tri, dim=1)
        lr = torch.cat(l_ref, dim=1)
        dmean = (lt - lr).abs().mean().item()
        dmax = (lt - lr).abs().max().item()
        am = (lt.argmax(-1) == lr.argmax(-1)).float().mean().item()
        print(f"32-layer E2E CUDA Decode Parity (T=256->260): mean|dLogit|={dmean:.5f}, max|dLogit|={dmax:.4f}, argmax_match={am*100:.1f}%", flush=True)
        assert dmean < 0.02 and am == 1.0

    tbl = qualia.table(
        "loompythia_triton_decode_bench",
        title=f"Fused Triton SRAM TPA decode latency & parity on {gpu_name}",
        replace_own=True,
    )
    rc = await tbl.write(rows, row_ids=[f"B{r['batch_size']}_T{r['t_glob']}" for r in rows])
    await tbl.flush()
    Path("preflight/artifacts/triton_decode_bench.json").write_text(json.dumps({"table_id": rc["table_id"], "rows": rows}, indent=2))
    print("Saved benchmark table_id =", rc["table_id"], flush=True)


if __name__ == "__main__":
    asyncio.run(main())
