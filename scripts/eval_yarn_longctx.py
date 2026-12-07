"""Proper YaRN (Peng et al., ICLR 2024; DeepSeek partial-RoPE mscale) long-context evaluation
for Full LoomPythia-2.8B (1x KV) vs. LoomPythia-2.8B-Splice (16.65x global TPA KV).

Matches HuggingFace transformers `_compute_yarn_parameters` exactly:
  - dim = 20 (partial RoPE, d_nope = 80, d_rope = 20), base = 10000.0, L_orig = 2048
  - beta_fast = 32, beta_slow = 1, truncate = True -> pairs 0..2 unstretched, 3..6 ramped, 7..9 interpolated by 1/s
  - mscale = 0.1 * ln(s) + 1.0 (tested in a quick pilot: RoPE-only cos/sin * mscale vs. full-attention softmax mscale^2)

Evaluates at s=2 (T=4096), s=4 (T=8192), and optionally s=8 (T=16384) on held-out single-doc LM
and chunk-0 passkey retrieval, recording all rows cleanly to `qualia.table("splice-yarn-longctx")`.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("HF_HOME", "/home/user/.cache/huggingface")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import qualia

from preflight.eval_longctx_extrapolation import (
    ARTIFACTS,
    BASE_MODEL_ID,
    SPLICE_MODEL_DIR,
    build_or_load_longctx_data,
    eval_lm_position_bins,
    eval_passkey,
    forward_base_chunked,
    make_passkey_probes,
)

OUT_JSON = ARTIFACTS / "eval_yarn_longctx.json"


def compute_yarn_inv_freq_and_mscale(
    dim: int = 20,
    base: float = 10000.0,
    factor: float = 2.0,
    original_max_pos: int = 2048,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    truncate: bool = True,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, float]:
    """Exact HuggingFace transformers `_compute_yarn_parameters` (Peng et al. 2024)."""
    if factor <= 1.0:
        pos_freqs = base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
        return 1.0 / pos_freqs, 1.0

    def find_correction_dim(num_rotations: float) -> float:
        return (dim * math.log(original_max_pos / (num_rotations * 2.0 * math.pi))) / (2.0 * math.log(base))

    low = find_correction_dim(beta_fast)
    high = find_correction_dim(beta_slow)
    if truncate:
        low = math.floor(low)
        high = math.ceil(high)
    low = max(low, 0)
    high = min(high, dim - 1)
    if low == high:
        high += 0.001

    pos_freqs = base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
    inv_extrap = 1.0 / pos_freqs
    inv_interp = 1.0 / (factor * pos_freqs)

    ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32, device=device) - low) / (high - low), 0.0, 1.0)
    extrap_factor = 1.0 - ramp
    inv_freq = inv_interp * (1.0 - extrap_factor) + inv_extrap * extrap_factor
    mscale = 0.1 * math.log(factor) + 1.0
    return inv_freq, mscale


def patch_model_yarn(model, factor: float, mscale_mode: str = "full_attn", original_max_pos: int = 2048):
    """Apply exact YaRN frequency ramp + attention temperature to Base or Splice LoomPythia."""
    inv_freq_cpu, mscale = compute_yarn_inv_freq_and_mscale(
        dim=20, base=10000.0, factor=factor, original_max_pos=original_max_pos
    )
    rope_amp = mscale if mscale_mode == "rope_only" else 1.0

    def _make_table_fn(inv_f: torch.Tensor, amp: float):
        def _table(self, positions: torch.Tensor, dtype: torch.dtype):
            angle = positions[..., None, None].float() * inv_f.to(positions.device)
            return (angle.cos() * amp).to(dtype), (angle.sin() * amp).to(dtype)
        return _table

    import types
    n_rot = 0
    for m in model.modules():
        if hasattr(m, "max_timescale") and hasattr(m, "min_timescale") and hasattr(m, "table"):
            m.table = types.MethodType(_make_table_fn(inv_freq_cpu, rope_amp), m)
            n_rot += 1
    assert n_rot > 0, "No RotaryEmbedding modules found"

    # For full_attn mode (DeepSeek-V2/V3 partial-RoPE YaRN): multiply softmax scale by mscale^2
    # Scale ONLY q_norm.weight by mscale^2 (leaving k_norm untouched) so BOTH local and global TPA keys
    # receive the exact same softmax temperature multiplier mscale^2 in both Base and Splice!
    for m in model.modules():
        if hasattr(m, "q_norm") and hasattr(m.q_norm, "weight"):
            if not hasattr(m, "_orig_q_norm_w"):
                m._orig_q_norm_w = m.q_norm.weight.detach().clone()
            scale_q = (mscale ** 2) if mscale_mode == "full_attn" else 1.0
            with torch.no_grad():
                m.q_norm.weight.copy_(m._orig_q_norm_w * scale_q)
    return mscale


async def record_to_qualia(results: dict) -> str:
    records = []
    row_ids = []
    for key, val in results.items():
        records.append({
            "run_key": key,
            "model": val["model"],
            "seq_len": int(val["seq_len"]),
            "yarn_factor": float(val["yarn_factor"]),
            "mscale_mode": str(val["mscale_mode"]),
            "loss_ge128": round(val["lm"]["loss_ge128"], 4) if "lm" in val else None,
            "ppl_ge128": round(val["lm"]["ppl_ge128"], 3) if "lm" in val else None,
            "bin_2048_4096": round(val["lm"].get("bin_2048_4096", 0.0), 4) if ("lm" in val and "bin_2048_4096" in val["lm"]) else None,
            "bin_4096_8192": round(val["lm"].get("bin_4096_8192", 0.0), 4) if ("lm" in val and "bin_4096_8192" in val["lm"]) else None,
            "passkey_acc_pct": round(val["passkey"]["passkey_acc"] * 100.0, 2) if "passkey" in val else None,
            "passkey_nll": round(val["passkey"]["passkey_nll"], 4) if "passkey" in val else None,
        })
        row_ids.append(key)
    tbl = qualia.table("splice-yarn-longctx")
    receipt = await tbl.write(records, row_ids=row_ids)
    print("[Qualia] Table splice-yarn-longctx receipt:", receipt, flush=True)
    return str(receipt)


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)} | Proper YaRN evaluation", flush=True)
    tok = AutoTokenizer.from_pretrained(SPLICE_MODEL_DIR, trust_remote_code=True)
    data = build_or_load_longctx_data(tok)
    probes_4096 = make_passkey_probes(tok, 4096, n_probes=32)
    probes_8192 = make_passkey_probes(tok, 8192, n_probes=16)

    results = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}

    # Quick pilot on Base T=4096 (8 docs) to verify best mscale_mode (full_attn vs rope_only)
    print("\n=== Pilot: full_attn vs rope_only YaRN mscale on Base LoomPythia T=4096 (n=8) ===", flush=True)
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
    best_mode = "full_attn"
    best_loss = 1e9
    for mode in ("full_attn", "rope_only"):
        patch_model_yarn(base, factor=2.0, mscale_mode=mode)
        r = eval_lm_position_bins(base, data["t4096"][:8], use_chunked_base=True, desc=f"Pilot {mode}")
        print(f"  [Pilot Base T=4096 s=2 {mode:10s}] loss>=128={r['loss_ge128']:.4f} [2k-4k]={r['bin_2048_4096']:.4f}", flush=True)
        if r["loss_ge128"] < best_loss:
            best_loss = r["loss_ge128"]
            best_mode = mode
    print(f"--> Selected optimal YaRN mscale_mode = {best_mode}", flush=True)

    # Full eval on Base (s=2 @ 4K, s=4 @ 8K)
    for seq_len, factor in [(4096, 2.0), (8192, 4.0)]:
        key = f"base_full_mha_T{seq_len}_yarn_s{int(factor)}"
        if key not in results:
            patch_model_yarn(base, factor=factor, mscale_mode=best_mode)
            seqs = data["t4096"] if seq_len == 4096 else data["t8192"]
            probes = probes_4096 if seq_len == 4096 else probes_8192
            lm_r = eval_lm_position_bins(base, seqs, use_chunked_base=True, desc=f"LM {key}")
            pk_r = eval_passkey(base, tok, probes, use_chunked_base=True, desc=f"PK {key}")
            results[key] = {"model": "base_full_mha", "seq_len": seq_len, "yarn_factor": factor, "mscale_mode": best_mode, "lm": lm_r, "passkey": pk_r}
            OUT_JSON.write_text(json.dumps(results, indent=2))
            print(f"  [{key}] loss>=128={lm_r['loss_ge128']:.4f} (ppl={lm_r['ppl_ge128']:.2f}) | pk={pk_r['passkey_acc']*100:.1f}% (nll={pk_r['passkey_nll']:.3f})", flush=True)
    del base
    torch.cuda.empty_cache()

    # Full eval on Splice (s=2 @ 4K, s=4 @ 8K)
    splice = AutoModelForCausalLM.from_pretrained(SPLICE_MODEL_DIR, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
    for seq_len, factor in [(4096, 2.0), (8192, 4.0)]:
        key = f"splice_16_65x_T{seq_len}_yarn_s{int(factor)}"
        if key not in results:
            patch_model_yarn(splice, factor=factor, mscale_mode=best_mode)
            seqs = data["t4096"] if seq_len == 4096 else data["t8192"]
            probes = probes_4096 if seq_len == 4096 else probes_8192
            lm_r = eval_lm_position_bins(splice, seqs, is_splice=True, desc=f"LM {key}")
            pk_r = eval_passkey(splice, tok, probes, is_splice=True, desc=f"PK {key}")
            results[key] = {"model": "splice_16_65x", "seq_len": seq_len, "yarn_factor": factor, "mscale_mode": best_mode, "lm": lm_r, "passkey": pk_r}
            OUT_JSON.write_text(json.dumps(results, indent=2))
            print(f"  [{key}] loss>=128={lm_r['loss_ge128']:.4f} (ppl={lm_r['ppl_ge128']:.2f}) | pk={pk_r['passkey_acc']*100:.1f}% (nll={pk_r['passkey_nll']:.3f})", flush=True)
    del splice
    torch.cuda.empty_cache()

    asyncio.run(record_to_qualia(results))


if __name__ == "__main__":
    main()
