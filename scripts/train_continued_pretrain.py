"""Option C-2: 100% Pure NTP Continued Pre-Training + Mid-Training Cooldown at T=2048 on H100.

Architecture:
  - Merged Stage-2 LoomPythia-2.8B (2-opt similarity-grouped 8x4 heads, rank-16 unified TPA-KV,
    16.65x KV compression, W=128 block-recurrent trunk 28 + coda 4 layers).
  - Full 2.80B unfrozen with differential LR: 1.5e-4 on Attn/Loom/TPA, 3.0e-5 (0.2x) on FFN/Embed/LM.
  - FastV2 H100 kernels: native 4:1 GQA Joint FlashAttn-2 (strided zero-copy), Caiyun-AI Triton MWrite,
    packed 17->3 horizontal GEMMs, zero-copy O(M) Global KV buffer, 4-layer single-graph torch.compile.
  - WSD Schedule (366 steps x 81,920 tok/step = 30.0M unique single-doc T=2048 tokens):
      Phase 1 (steps 1..244, 20M tok): Warmup(20) + Stable LR, 40/20/20/20 ClimbMix/FineMath/Code/Cosmo.
      Phase 2 (steps 245..366, 10M tok): Cosine Cooldown -> 1e-5, 20/30/25/25 mid-training upsampling.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["HF_HOME"] = "/home/user/.cache/huggingface"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import qualia
from splice.data_four_domains import build_or_load_optc2_dataset
from splice.data_utils import get_tokenizer
from splice.fast_kernels import merge_lora_in_place
from splice.fast_kernels_v2 import FastV2BlockRecurrentTPALoomPythia
from splice.loom_tpa_surgery import inject_lora_on_attention, permute_loompythia_heads

ARTIFACTS = Path("preflight/artifacts")
ARTIFACTS.mkdir(parents=True, exist_ok=True)

H100_PEAK_BF16_TFLOPS = 989.0
N_PARAMS_MODEL = 2.80e9
DOMAINS = ("climbmix", "finemath", "code", "cosmopedia")


@torch.no_grad()
def eval_full_base_per_pos(base_model, seqs: torch.Tensor, batch_size: int = 8) -> Dict[str, float]:
    """Exact Full-attention LoomPythia-2.8B per-position loss with chunked lm_head."""
    base_model.eval()
    lm_w = base_model.lm_head.weight
    losses = []
    for i in range(0, seqs.shape[0], batch_size):
        ids = seqs[i : i + batch_size].cuda(non_blocking=True)
        out = base_model.model(input_ids=ids, use_cache=False)
        h = out.last_hidden_state
        B, T, _ = h.shape
        pp = torch.empty((B, T - 1), dtype=torch.float32, device=h.device)
        for s in range(0, T - 1, 256):
            e = min(s + 256, T - 1)
            logits = F.linear(h[:, s:e, :], lm_w).float()
            pp[:, s:e] = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                ids[:, s + 1 : e + 1].reshape(-1),
                reduction="none",
            ).view(B, e - s)
        losses.append(pp.cpu())
    all_pp = torch.cat(losses, dim=0)  # [N, T-1]
    loss_all = all_pp.mean().item()
    loss_lt128 = all_pp[:, :127].mean().item()
    loss_ge128 = all_pp[:, 127:].mean().item()
    # Also compute 2nd half (t >= 1024) when T == 2048!
    loss_ge1024 = all_pp[:, 1023:].mean().item() if all_pp.shape[1] >= 1024 else loss_ge128
    return {
        "loss_all": loss_all,
        "ppl_all": math.exp(min(loss_all, 20.0)),
        "loss_lt128": loss_lt128,
        "loss_ge128": loss_ge128,
        "ppl_ge128": math.exp(min(loss_ge128, 20.0)),
        "loss_ge1024": loss_ge1024,
        "ppl_ge1024": math.exp(min(loss_ge1024, 20.0)),
    }


@torch.no_grad()
def eval_fastv2_per_pos(v2: FastV2BlockRecurrentTPALoomPythia, seqs: torch.Tensor, mode: str = "tpa_recurrent", batch_size: int = 8) -> Dict[str, float]:
    """Exact FastV2 per-position loss (tpa_recurrent or swa)."""
    was_training = v2.training
    was_compile = v2.compile_layers
    v2.eval()
    v2.compile_layers = False  # eval with varying batch_size / T=1024 vs T=2048 stays uncompiled & fast
    losses = []
    for i in range(0, seqs.shape[0], batch_size):
        ids = seqs[i : i + batch_size].cuda(non_blocking=True)
        pp = v2.forward_per_pos_loss(ids, mode=mode)
        losses.append(pp.cpu())
    v2.compile_layers = was_compile
    if was_training:
        v2.train()
    all_pp = torch.cat(losses, dim=0)
    loss_all = all_pp.mean().item()
    loss_lt128 = all_pp[:, :127].mean().item()
    loss_ge128 = all_pp[:, 127:].mean().item()
    loss_ge1024 = all_pp[:, 1023:].mean().item() if all_pp.shape[1] >= 1024 else loss_ge128
    return {
        "loss_all": loss_all,
        "ppl_all": math.exp(min(loss_all, 20.0)),
        "loss_lt128": loss_lt128,
        "loss_ge128": loss_ge128,
        "ppl_ge128": math.exp(min(loss_ge128, 20.0)),
        "loss_ge1024": loss_ge1024,
        "ppl_ge1024": math.exp(min(loss_ge1024, 20.0)),
    }


@torch.no_grad()
def eval_passkey_fast(model_or_v2, tok, probes: list, mode: str = "tpa_recurrent", is_full_base: bool = False) -> Dict[str, float]:
    """Exact passkey retrieval accuracy & mean NLL matching preflight/eval_utils.py protocol."""
    if not is_full_base:
        was_training = model_or_v2.training
        was_compile = model_or_v2.compile_layers
        model_or_v2.eval()
        model_or_v2.compile_layers = False
        lm_w = model_or_v2.base_model.lm_head.weight
        W = model_or_v2.chunk_size
    else:
        model_or_v2.eval()
        lm_w = model_or_v2.lm_head.weight
        W = 128

    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    exact_hits = 0
    nlls = []

    for prompt_ids, code, _ in probes:
        code_ids = tok.encode(" " + code, add_special_tokens=False)
        p_len = prompt_ids.shape[1]
        full_ids = prompt_ids[0].tolist() + code_ids
        pad_len = (W - (len(full_ids) % W)) % W
        inp = torch.tensor([full_ids + [eos_id] * pad_len], dtype=torch.long, device="cuda")

        if is_full_base:
            h = model_or_v2.model(input_ids=inp, use_cache=False).last_hidden_state
        else:
            h = model_or_v2.forward_chunks(inp, mode=mode)

        target_t = torch.tensor(code_ids, dtype=torch.long, device="cuda")
        logits = F.linear(h[0, p_len - 1 : p_len - 1 + len(code_ids), :], lm_w).float()
        preds = logits.argmax(dim=-1)
        if torch.equal(preds, target_t):
            exact_hits += 1
        nlls.append(F.cross_entropy(logits, target_t).item())

    if not is_full_base:
        model_or_v2.compile_layers = was_compile
        if was_training:
            model_or_v2.train()

    return {
        "passkey_exact_acc": exact_hits / max(len(probes), 1),
        "passkey_mean_nll": float(np.mean(nlls)),
        "passkey_hits": exact_hits,
        "passkey_n": len(probes),
    }


def evaluate_all_benchmarks(v2, tok, data_payload: dict, label: str = "") -> Dict[str, dict]:
    t0 = time.time()
    out: Dict[str, dict] = {"domains_2048": {}}
    for d in DOMAINS:
        out["domains_2048"][d] = eval_fastv2_per_pos(v2, data_payload["val_2048"][d], mode="tpa_recurrent", batch_size=8)
    out["mean_2048"] = {
        k: float(np.mean([out["domains_2048"][d][k] for d in DOMAINS]))
        for k in ("loss_all", "loss_lt128", "loss_ge128", "loss_ge1024")
    }
    out["mean_2048"]["ppl_ge128"] = math.exp(out["mean_2048"]["loss_ge128"])
    out["mean_2048"]["ppl_ge1024"] = math.exp(out["mean_2048"]["loss_ge1024"])

    out["climbmix_1024"] = eval_fastv2_per_pos(v2, data_payload["val_1024_climbmix"], mode="tpa_recurrent", batch_size=8)
    out["passkey_2048"] = eval_passkey_fast(v2, tok, data_payload["probes_2048"], mode="tpa_recurrent")
    out["passkey_1024"] = eval_passkey_fast(v2, tok, data_payload["probes_1024"], mode="tpa_recurrent")

    dt = time.time() - t0
    m = out["mean_2048"]
    c1k = out["climbmix_1024"]
    pk2 = out["passkey_2048"]
    pk1 = out["passkey_1024"]
    print(
        f"\n[EVAL {label} ({dt:.1f}s)] 4-Dom T=2048 mean ge128={m['loss_ge128']:.4f} (PPL {m['ppl_ge128']:.2f}, ge1024={m['loss_ge1024']:.4f}) | "
        f"CM1k ge128={c1k['loss_ge128']:.4f} | PK2k={pk2['passkey_exact_acc']*100:.1f}% (nll={pk2['passkey_mean_nll']:.3f}) | "
        f"PK1k={pk1['passkey_exact_acc']*100:.1f}% (nll={pk1['passkey_mean_nll']:.3f})",
        flush=True,
    )
    for d in DOMAINS:
        r = out["domains_2048"][d]
        print(
            f"   {d:11s} T=2048 | all={r['loss_all']:.4f} | <128={r['loss_lt128']:.4f} | "
            f">=128={r['loss_ge128']:.4f} (PPL {r['ppl_ge128']:.2f}) | >=1024={r['loss_ge1024']:.4f}",
            flush=True,
        )
    return out


def compute_baselines_if_needed(base_model, tok, data_payload: dict) -> dict:
    path = ARTIFACTS / "optc2_baselines_T2048.json"
    if path.exists():
        print(f"Loaded cached T=2048 baselines from {path}", flush=True)
        return json.loads(path.read_text())

    print("\n=== Computing Exact T=2048 4-Domain Baselines (Full LoomPythia-2.8B & SWA-128) ===", flush=True)
    t0 = time.time()
    res = {"full": {"domains_2048": {}}, "swa": {"domains_2048": {}}}

    # 1. Full LoomPythia-2.8B
    for d in DOMAINS:
        res["full"]["domains_2048"][d] = eval_full_base_per_pos(base_model, data_payload["val_2048"][d], batch_size=8)
    res["full"]["mean_2048"] = {
        k: float(np.mean([res["full"]["domains_2048"][d][k] for d in DOMAINS]))
        for k in ("loss_all", "loss_lt128", "loss_ge128", "loss_ge1024")
    }
    res["full"]["mean_2048"]["ppl_ge128"] = math.exp(res["full"]["mean_2048"]["loss_ge128"])
    res["full"]["climbmix_1024"] = eval_full_base_per_pos(base_model, data_payload["val_1024_climbmix"], batch_size=8)
    res["full"]["passkey_2048"] = eval_passkey_fast(base_model, tok, data_payload["probes_2048"], is_full_base=True)
    res["full"]["passkey_1024"] = eval_passkey_fast(base_model, tok, data_payload["probes_1024"], is_full_base=True)

    # 2. SWA-128 using temporary FastV2 wrapper (uncompiled, read-only)
    tmp_v2 = FastV2BlockRecurrentTPALoomPythia(
        base_model, chunk_size=128, n_trunk_layers=28, n_kv_groups=8,
        use_grad_checkpoint=False, compile_layers=False, compile_tpa=False,
    )
    for d in DOMAINS:
        res["swa"]["domains_2048"][d] = eval_fastv2_per_pos(tmp_v2, data_payload["val_2048"][d], mode="swa", batch_size=8)
    res["swa"]["mean_2048"] = {
        k: float(np.mean([res["swa"]["domains_2048"][d][k] for d in DOMAINS]))
        for k in ("loss_all", "loss_lt128", "loss_ge128", "loss_ge1024")
    }
    res["swa"]["mean_2048"]["ppl_ge128"] = math.exp(res["swa"]["mean_2048"]["loss_ge128"])
    res["swa"]["climbmix_1024"] = eval_fastv2_per_pos(tmp_v2, data_payload["val_1024_climbmix"], mode="swa", batch_size=8)
    res["swa"]["passkey_2048"] = eval_passkey_fast(tmp_v2, tok, data_payload["probes_2048"], mode="swa")
    res["swa"]["passkey_1024"] = eval_passkey_fast(tmp_v2, tok, data_payload["probes_1024"], mode="swa")

    del tmp_v2
    gc.collect()
    torch.cuda.empty_cache()

    path.write_text(json.dumps(res, indent=2))
    print(
        f"Baselines T=2048 done in {time.time()-t0:.1f}s | "
        f"Full mean_ge128={res['full']['mean_2048']['loss_ge128']:.4f} (PK2k={res['full']['passkey_2048']['passkey_exact_acc']*100:.1f}%) | "
        f"SWA mean_ge128={res['swa']['mean_2048']['loss_ge128']:.4f} (PK2k={res['swa']['passkey_2048']['passkey_exact_acc']*100:.1f}%)",
        flush=True,
    )
    for d in DOMAINS:
        rf = res["full"]["domains_2048"][d]["loss_ge128"]
        rs = res["swa"]["domains_2048"][d]["loss_ge128"]
        print(f"   {d:11s} T=2048 ge128 | Full={rf:.4f} | SWA={rs:.4f} | Gap={rs-rf:+.4f}", flush=True)
    return res


def build_param_groups(v2: FastV2BlockRecurrentTPALoomPythia, base_lr: float, ffn_lr_mult: float = 0.2, wd: float = 0.1):
    """Build 4 differential-LR AdamW groups covering all 2.80B active params."""
    g_attn_dec, g_attn_nod, g_ffn_dec, g_ffn_nod = [], [], [], []
    for name, p in v2.named_parameters():
        if not p.requires_grad:
            continue
        is_ffn_emb = (
            ".ffn_x." in name
            or ".ffn_m." in name
            or "embed_tokens" in name
            or "embed_write" in name
            or "lm_head" in name
        )
        is_decay = (
            p.ndim >= 2
            and not name.endswith(".bias")
            and "norm" not in name.lower()
            and "q_bar" not in name
        )
        if is_ffn_emb:
            (g_ffn_dec if is_decay else g_ffn_nod).append(p)
        else:
            (g_attn_dec if is_decay else g_attn_nod).append(p)

    n_attn = sum(p.numel() for p in g_attn_dec + g_attn_nod)
    n_ffn = sum(p.numel() for p in g_ffn_dec + g_ffn_nod)
    print(
        f"Differential-LR Param Groups | Attn+Loom+TPA (1.0x LR={base_lr:.1e}): {n_attn/1e6:.1f}M | "
        f"FFN+Embed+LM ({ffn_lr_mult}x LR={base_lr*ffn_lr_mult:.1e}): {n_ffn/1e6:.1f}M | "
        f"Total: {(n_attn+n_ffn)/1e9:.3f}B",
        flush=True,
    )
    return [
        {"params": g_attn_dec, "lr": base_lr, "weight_decay": wd, "lr_mult": 1.0},
        {"params": g_attn_nod, "lr": base_lr, "weight_decay": 0.0, "lr_mult": 1.0},
        {"params": g_ffn_dec, "lr": base_lr * ffn_lr_mult, "weight_decay": wd, "lr_mult": ffn_lr_mult},
        {"params": g_ffn_nod, "lr": base_lr * ffn_lr_mult, "weight_decay": 0.0, "lr_mult": ffn_lr_mult},
    ]


def get_wsd_lr_factor(step: int, warmup_steps: int, phase1_steps: int, total_steps: int, min_ratio: float = 1.0 / 15.0) -> float:
    if step <= warmup_steps:
        return max(0.05, step / float(warmup_steps))
    if step <= phase1_steps:
        return 1.0
    # Phase 2 cosine cooldown from 1.0 -> min_ratio
    prog = (step - phase1_steps) / float(max(1, total_steps - phase1_steps))
    prog = min(max(prog, 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def save_unpacked_checkpoint(v2: FastV2BlockRecurrentTPALoomPythia, path: Path, meta: dict):
    """Unpack packed GEMM weights back to standard LoomPythia state_dict and save atomically."""
    v2.unpack_to_base()
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "base_model": {k: v.detach().cpu() for k, v in v2.base_model.state_dict().items()},
            "tpa_writer": {k: v.detach().cpu() for k, v in v2.tpa_writer.state_dict().items()},
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)
    print(f"Saved unpacked checkpoint -> {path} ({path.stat().st_size/1e9:.2f} GB)", flush=True)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total_steps", type=int, default=366)       # 366 * 81,920 = 29.98M tokens
    parser.add_argument("--phase1_steps", type=int, default=244)      # 244 * 81,920 = 19.99M tokens (67%)
    parser.add_argument("--warmup_steps", type=int, default=20)
    parser.add_argument("--micro_batch", type=int, default=20)        # 20 x 2048 = 40,960 tok/microbatch (6501 tok/s!)
    parser.add_argument("--grad_accum", type=int, default=2)          # 40 x 2048 = 81,920 tok/step
    parser.add_argument("--base_lr", type=float, default=1.5e-4)
    parser.add_argument("--ffn_lr_mult", type=float, default=0.2)
    parser.add_argument("--eval_every", type=int, default=122)        # eval at steps 0, 122, 244, 366
    parser.add_argument("--ckpt_every", type=int, default=61)         # save every ~13 min
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    # 1. Load 4-domain T=2048 dataset & tokenizer
    tok = get_tokenizer()
    data_payload = build_or_load_optc2_dataset(seq_len=2048)

    # 2. Load raw LoomPythia-2.8B & compute exact T=2048 Full / SWA baselines first
    print("Loading Caiyun-AI/LoomPythia-2.8B (bf16)...", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        "Caiyun-AI/LoomPythia-2.8B", trust_remote_code=True, dtype=torch.bfloat16
    ).cuda()
    baselines = compute_baselines_if_needed(base_model, tok, data_payload)

    # 3. Apply clustered head permutation + load & merge Stage 2 LoRA (or resume Option C-2!)
    hc = torch.load(ARTIFACTS / "head_clustering_g8.pt", weights_only=False)
    permute_loompythia_heads(base_model, hc["perms"])

    latest_ckpt_path = ARTIFACTS / "optc2_latest.pt"
    start_step = 0
    best_val_ge128 = float("inf")
    domain_cursors = {d: 0 for d in DOMAINS}
    eval_history: Dict[str, dict] = {}

    if args.resume and latest_ckpt_path.exists():
        print(f"Resuming Option C-2 from {latest_ckpt_path}...", flush=True)
        ck = torch.load(latest_ckpt_path, map_location="cuda", weights_only=False)
        base_model.load_state_dict(ck["base_model"])
        tpa_sd = ck["tpa_writer"]
        meta = ck["meta"]
        start_step = int(meta["step"])
        best_val_ge128 = float(meta["best_val_ge128"])
        domain_cursors = dict(meta["domain_cursors"])
        eval_history = dict(meta.get("eval_history", {}))
    else:
        inject_lora_on_attention(base_model, rank=16, alpha=32.0)
        s2 = torch.load(ARTIFACTS / "best_stage2_surgery.pt", map_location="cuda", weights_only=False)
        own = base_model.state_dict()
        for k, v in s2["lora"].items():
            if k in own:
                own[k].copy_(v.to(own[k].dtype))
        n_merged = merge_lora_in_place(base_model)
        print(f"Merged {n_merged} Stage-2 LoRA adapters into base weights.", flush=True)
        tpa_sd = s2["tpa_writer"]

    # Unfreeze full 2.8B backbone BEFORE packing so packed layers freeze only replaced originals
    for p in base_model.parameters():
        p.requires_grad_(True)

    v2 = FastV2BlockRecurrentTPALoomPythia(
        base_model,
        chunk_size=128,
        n_trunk_layers=28,
        n_kv_groups=8,
        rank_k=16,
        rank_v=16,
        use_grad_checkpoint=True,
        compile_layers=True,
        compile_tpa=True,
    )
    v2.use_4layer_compile = True
    v2.tpa_writer.load_state_dict(tpa_sd)
    v2.tpa_writer.to(device="cuda", dtype=torch.bfloat16)
    for p in v2.tpa_writer.parameters():
        p.requires_grad_(True)

    # 4. Build differential-LR fused AdamW optimizer
    param_groups = build_param_groups(v2, base_lr=args.base_lr, ffn_lr_mult=args.ffn_lr_mult, wd=0.1)
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8, fused=True)
    all_trainable = [p for g in param_groups for p in g["params"]]

    # 5. Live training table + eval comparison table
    train_tbl = qualia.table(
        "loompythia_optc2_training",
        title="Option C-2 Pure-NTP T=2048 training trajectory (30M tokens, full 2.8B)",
        replace_own=not args.resume,
    )
    eval_tbl = qualia.table(
        "loompythia_optc2_eval",
        title="Option C-2 4-domain T=2048 and T=1024 held-out evaluation vs Full and SWA-128",
        replace_own=not args.resume,
    )

    def _make_eval_rows(tag: str, tokens_m: float, ev: dict) -> List[dict]:
        rows = []
        for d in DOMAINS:
            r = ev["domains_2048"][d]
            f_ge = baselines["full"]["domains_2048"][d]["loss_ge128"]
            s_ge = baselines["swa"]["domains_2048"][d]["loss_ge128"]
            rec = 100.0 * (s_ge - r["loss_ge128"]) / max(s_ge - f_ge, 1e-6)
            rows.append({
                "variant": tag,
                "domain": d,
                "tokens_m": round(tokens_m, 2),
                "loss_all": round(r["loss_all"], 4),
                "loss_lt128": round(r["loss_lt128"], 4),
                "loss_ge128": round(r["loss_ge128"], 4),
                "ppl_ge128": round(r["ppl_ge128"], 2),
                "loss_ge1024": round(r["loss_ge1024"], 4),
                "gap_recovery_pct": round(rec, 1),
                "passkey_2k_acc": round(ev["passkey_2048"]["passkey_exact_acc"], 4),
                "passkey_2k_nll": round(ev["passkey_2048"]["passkey_mean_nll"], 4),
                "cm1k_ge128": round(ev["climbmix_1024"]["loss_ge128"], 4),
            })
        # Macro mean row
        m = ev["mean_2048"]
        f_m = baselines["full"]["mean_2048"]["loss_ge128"]
        s_m = baselines["swa"]["mean_2048"]["loss_ge128"]
        rec_m = 100.0 * (s_m - m["loss_ge128"]) / max(s_m - f_m, 1e-6)
        rows.append({
            "variant": tag,
            "domain": "mean_4dom",
            "tokens_m": round(tokens_m, 2),
            "loss_all": round(m["loss_all"], 4),
            "loss_lt128": round(m["loss_lt128"], 4),
            "loss_ge128": round(m["loss_ge128"], 4),
            "ppl_ge128": round(m["ppl_ge128"], 2),
            "loss_ge1024": round(m["loss_ge1024"], 4),
            "gap_recovery_pct": round(rec_m, 1),
            "passkey_2k_acc": round(ev["passkey_2048"]["passkey_exact_acc"], 4),
            "passkey_2k_nll": round(ev["passkey_2048"]["passkey_mean_nll"], 4),
            "cm1k_ge128": round(ev["climbmix_1024"]["loss_ge128"], 4),
        })
        return rows

    train_table_id = ""
    eval_table_id = ""

    # Record baseline rows + Step-0 (merged Stage 2) eval on fresh start
    if start_step == 0:
        b_rows = _make_eval_rows("full_baseline", 0.0, baselines["full"]) + _make_eval_rows("swa_128_baseline", 0.0, baselines["swa"])
        ev0 = evaluate_all_benchmarks(v2, tok, data_payload, label="step_0_stage2_merged")
        eval_history["step_0"] = ev0
        best_val_ge128 = ev0["mean_2048"]["loss_ge128"]
        b_rows += _make_eval_rows("optc2_step_0_stage2", 0.0, ev0)
        rc_ev = await eval_tbl.write(b_rows, row_ids=[f"{r['variant']}_{r['domain']}" for r in b_rows])
        eval_table_id = rc_ev["table_id"]
        await eval_tbl.flush()

        # Seed step 0 in training curve table
        rc_tr = await train_tbl.write(
            [{
                "step": 0,
                "tokens_m": 0.0,
                "phase": "init",
                "train_loss": round(ev0["mean_2048"]["loss_all"], 4),
                "grad_norm": 0.0,
                "lr_attn": 0.0,
                "lr_ffn": 0.0,
                "tok_per_s": 0.0,
                "mfu_pct": 0.0,
                "vram_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
                "val_4dom_ge128": round(ev0["mean_2048"]["loss_ge128"], 4),
                "val_cm1k_ge128": round(ev0["climbmix_1024"]["loss_ge128"], 4),
                "val_pk2k_acc": round(ev0["passkey_2048"]["passkey_exact_acc"], 4),
                "val_pk2k_nll": round(ev0["passkey_2048"]["passkey_mean_nll"], 4),
            }],
            row_ids=["step_0"],
        )
        train_table_id = rc_tr["table_id"]
        await train_tbl.flush()
        print(f"Live tables initialized: train_tbl={train_table_id}, eval_tbl={eval_table_id}", flush=True)

    # Deterministic per-domain shuffled training pools (zero repeat across all 30M tokens!)
    rng = np.random.default_rng(42)
    train_pools = {}
    for d in DOMAINS:
        t = data_payload["train_2048"][d]
        perm = torch.from_numpy(rng.permutation(t.shape[0]))
        train_pools[d] = t[perm]

    def sample_step_batch(step: int) -> torch.Tensor:
        # Total B_eff = micro_batch * grad_accum = 40 seqs/step (81,920 tok/step)
        if step <= args.phase1_steps:
            counts = {"climbmix": 16, "finemath": 8, "code": 8, "cosmopedia": 8}  # 40/20/20/20
        else:
            counts = {"climbmix": 8, "finemath": 12, "code": 10, "cosmopedia": 10}  # 20/30/25/25
        chunks = []
        for d, k in counts.items():
            pool = train_pools[d]
            cur = domain_cursors[d]
            if cur + k <= pool.shape[0]:
                chunks.append(pool[cur : cur + k])
                domain_cursors[d] = cur + k
            else:
                # Wrap cleanly if needed
                rem = pool.shape[0] - cur
                chunks.append(torch.cat([pool[cur:], pool[: k - rem]], dim=0))
                domain_cursors[d] = k - rem
        batch = torch.cat(chunks, dim=0)
        # Shuffle within step so both microbatches have balanced domain mix
        idx = torch.randperm(batch.shape[0])
        return batch[idx]

    # 6. Training loop
    v2.train()
    toks_per_step = args.micro_batch * args.grad_accum * 2048
    t_run_start = time.time()
    nonfinite_streak = 0
    pbar = tqdm(range(start_step + 1, args.total_steps + 1), desc="Option C-2 T=2048", unit="step")

    for step in pbar:
        phase = "phase1_pretrain" if step <= args.phase1_steps else "phase2_cooldown"
        lr_fac = get_wsd_lr_factor(step, args.warmup_steps, args.phase1_steps, args.total_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = args.base_lr * pg["lr_mult"] * lr_fac

        batch_cpu = sample_step_batch(step)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t_step0 = time.perf_counter()

        loss_accum = 0.0
        for mb in range(args.grad_accum):
            mb_ids = batch_cpu[mb * args.micro_batch : (mb + 1) * args.micro_batch].cuda(non_blocking=True)
            loss = v2.forward_loss(mb_ids, mode="tpa_recurrent", block_ckpt_size=4, ce_slice_tokens=512)
            (loss / args.grad_accum).backward()
            loss_accum += loss.item() / args.grad_accum

        grad_norm = torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).item()
        if not math.isfinite(loss_accum) or not math.isfinite(grad_norm):
            nonfinite_streak += 1
            print(f"[WARN] step {step}: non-finite loss={loss_accum} grad_norm={grad_norm} (streak={nonfinite_streak})", flush=True)
            optimizer.zero_grad(set_to_none=True)
            if nonfinite_streak >= 3:
                print("[ERROR] 3 consecutive non-finite steps; stopping safely.", flush=True)
                break
            continue
        nonfinite_streak = 0

        optimizer.step()
        torch.cuda.synchronize()
        dt_step = time.perf_counter() - t_step0
        tok_s = toks_per_step / dt_step
        mfu_pct = 100.0 * (6.0 * N_PARAMS_MODEL * tok_s) / (H100_PEAK_BF16_TFLOPS * 1e12)
        vram_gb = torch.cuda.max_memory_allocated() / 1e9
        tokens_m = (step * toks_per_step) / 1e6

        pbar.set_postfix(
            loss=f"{loss_accum:.4f}",
            gn=f"{grad_norm:.2f}",
            lr=f"{args.base_lr*lr_fac:.1e}",
            tps=f"{tok_s:.0f}",
            ph="P1" if phase == "phase1_pretrain" else "P2",
        )

        # Periodic evaluation
        ev_now = None
        if step % args.eval_every == 0 or step == args.total_steps:
            ev_now = evaluate_all_benchmarks(v2, tok, data_payload, label=f"step_{step}_{phase}")
            eval_history[f"step_{step}"] = ev_now
            e_rows = _make_eval_rows(f"optc2_step_{step}", tokens_m, ev_now)
            rc_ev = await eval_tbl.write(e_rows, row_ids=[f"{r['variant']}_{r['domain']}" for r in e_rows])
            eval_table_id = rc_ev["table_id"]
            await eval_tbl.flush()
            if ev_now["mean_2048"]["loss_ge128"] < best_val_ge128:
                best_val_ge128 = ev_now["mean_2048"]["loss_ge128"]
                save_unpacked_checkpoint(
                    v2,
                    ARTIFACTS / "optc2_best.pt",
                    {"step": step, "tokens_m": tokens_m, "best_val_ge128": best_val_ge128, "domain_cursors": domain_cursors, "eval_history": eval_history},
                )

        # Stream live metrics every 5 steps (and on every eval step)
        if step % 5 == 0 or ev_now is not None or step == 1:
            row = {
                "step": step,
                "tokens_m": round(tokens_m, 3),
                "phase": phase,
                "train_loss": round(loss_accum, 4),
                "grad_norm": round(grad_norm, 4),
                "lr_attn": round(args.base_lr * lr_fac, 8),
                "lr_ffn": round(args.base_lr * args.ffn_lr_mult * lr_fac, 8),
                "tok_per_s": round(tok_s, 1),
                "mfu_pct": round(mfu_pct, 2),
                "vram_gb": round(vram_gb, 2),
                "val_4dom_ge128": round(ev_now["mean_2048"]["loss_ge128"], 4) if ev_now else float("nan"),
                "val_cm1k_ge128": round(ev_now["climbmix_1024"]["loss_ge128"], 4) if ev_now else float("nan"),
                "val_pk2k_acc": round(ev_now["passkey_2048"]["passkey_exact_acc"], 4) if ev_now else float("nan"),
                "val_pk2k_nll": round(ev_now["passkey_2048"]["passkey_mean_nll"], 4) if ev_now else float("nan"),
            }
            rc_tr = await train_tbl.write([row], row_ids=[f"step_{step}"])
            train_table_id = rc_tr["table_id"]
            await train_tbl.flush()

        # Spot-safe periodic checkpoint
        if step % args.ckpt_every == 0 or step == args.total_steps:
            save_unpacked_checkpoint(
                v2,
                latest_ckpt_path,
                {"step": step, "tokens_m": tokens_m, "best_val_ge128": best_val_ge128, "domain_cursors": domain_cursors, "eval_history": eval_history},
            )

    total_elapsed = time.time() - t_run_start
    summary = {
        "total_steps": args.total_steps,
        "total_tokens_m": round(args.total_steps * toks_per_step / 1e6, 2),
        "elapsed_s": round(total_elapsed, 1),
        "best_val_ge128": best_val_ge128,
        "baselines": baselines,
        "eval_history": eval_history,
        "train_table_id": train_table_id,
        "eval_table_id": eval_table_id,
    }
    (ARTIFACTS / "optc2_final_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nOption C-2 COMPLETE in {total_elapsed/60:.1f} min | best 4-dom T=2048 ge128={best_val_ge128:.4f} | "
          f"train_tbl={train_table_id} | eval_tbl={eval_table_id}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
