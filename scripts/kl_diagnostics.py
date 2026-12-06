"""Compute Statistics 1-4 justifying or invalidating teacher KL distillation on Stage 2 checkpoint.

Evaluates across four domains (ClimbMix, FineMath, CodeParrot, Cosmopedia-v2) on single-document
T=1024 sequences:
  1. Per-group (tpa_writer vs lora_attn) and per-domain gradient alignment cos(g_KL, g_NTP),
     plus selective-KL alignment cos(g_KL_sel, g_NTP), and microbatch variance ratio Var(NTP)/Var(KL).
  2. Token-level teacher-advantage decomposition Delta_t = L_S(t) - L_T(t) on t >= 128:
     fraction teacher-better vs student-better, positive vs negative mass, top-5%/10% tail concentration,
     and gap share on long-range-dependent tokens (L_SWA - L_T > 0.1).
  3. Domain-stratified teacher quality (L_T, PPL_T, entropy H(p_T)) and long-range gap (L_SWA - L_T)
     plus Stage 2 recovery %.
  4. KL-to-excess-CE ratio D_KL(p_T || p_S) / (L_S - L_T) and wasted KL mass on student-better tokens.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["HF_HOME"] = "/home/user/.cache/huggingface"

import numpy as np
import qualia
import torch
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM

from splice.data_utils import DATA_DIR, build_or_load_long_doc_splits, get_tokenizer
from splice.loom_tpa_surgery import (
    BlockRecurrentTPALoomPythia,
    LoRALinear,
    disable_lora,
    inject_lora_on_attention,
    permute_loompythia_heads,
)

ARTIFACTS = Path("preflight/artifacts")
ARTIFACTS.mkdir(parents=True, exist_ok=True)


DOMAIN_SPECS = [
    ("climbmix", "karpathy/climbmix-400b-shuffle", None, "text"),
    ("finemath", "HuggingFaceTB/finemath", "finemath-3plus", "text"),
    ("code", "codeparrot/codeparrot-clean", None, "content"),
    ("cosmopedia", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "text"),
]


def load_domain_eval_batches(tok, seq_len: int = 1024, n_per_domain: int = 24) -> Dict[str, torch.Tensor]:
    """Stream n_per_domain single-document T=1024 sequences for each domain (cached locally)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_DIR / f"kl_diag_4domains_T{seq_len}_n{n_per_domain}.pt"
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    out: Dict[str, torch.Tensor] = {}
    # Reuse held-out ClimbMix val split for exact apples-to-apples comparison
    cm_splits = build_or_load_long_doc_splits(seq_len=seq_len, n_val=64, n_calib=16, n_train=1024)
    out["climbmix"] = cm_splits["val"][:n_per_domain].clone()

    for name, repo, cfg, field in DOMAIN_SPECS:
        if name == "climbmix":
            continue
        print(f"Streaming {n_per_domain} single-doc T={seq_len} sequences from {name} ({repo})...", flush=True)
        ds = load_dataset(repo, cfg, split="train", streaming=True) if cfg else load_dataset(repo, split="train", streaming=True)
        seqs: List[List[int]] = []
        seen = 0
        for row in ds:
            seen += 1
            txt = row.get(field, "") or ""
            if len(txt) < seq_len * 3:
                continue
            ids = tok.encode(txt, add_special_tokens=False)
            if len(ids) >= seq_len:
                seqs.append(ids[:seq_len])
                if len(seqs) >= n_per_domain:
                    break
            if seen >= 20000 and len(seqs) >= 8:
                break
        assert len(seqs) >= 8, f"Too few long docs for {name}: {len(seqs)}"
        out[name] = torch.tensor(seqs, dtype=torch.long)
        print(f"  {name}: collected {len(seqs)} docs (scanned {seen})", flush=True)

    torch.save(out, cache_path)
    return out


def _flatten_grads(params: List[torch.nn.Parameter]) -> torch.Tensor:
    parts = []
    for p in params:
        if p.grad is None:
            parts.append(torch.zeros(p.numel(), dtype=torch.float32, device=p.device))
        else:
            parts.append(p.grad.detach().float().reshape(-1))
    return torch.cat(parts)


def _grad_stats(grads_kl: List[torch.Tensor], grads_ntp: List[torch.Tensor]) -> Dict[str, float]:
    """Compute expected-gradient cosine similarity, per-batch cosine, variance ratio, and norm ratio."""
    G_kl = torch.stack(grads_kl, dim=0)    # [M, P]
    G_ntp = torch.stack(grads_ntp, dim=0)  # [M, P]
    mean_kl = G_kl.mean(dim=0)
    mean_ntp = G_ntp.mean(dim=0)

    cos_mean = float(F.cosine_similarity(mean_kl[None], mean_ntp[None]).item())
    cos_per = F.cosine_similarity(G_kl, G_ntp, dim=-1)
    cos_batch_mean = float(cos_per.mean().item())
    cos_batch_std = float(cos_per.std().item())

    # Unbiased trace variance across microbatches: E[||g_i - g_bar||^2]
    var_kl = float((G_kl - mean_kl[None]).pow(2).sum(dim=-1).mean().item())
    var_ntp = float((G_ntp - mean_ntp[None]).pow(2).sum(dim=-1).mean().item())
    var_ratio = float(var_ntp / max(var_kl, 1e-12))

    # Signal-to-noise ratio ||E[g]||^2 / E[||g - E[g]||^2]
    snr_kl = float(mean_kl.pow(2).sum().item() / max(var_kl, 1e-12))
    snr_ntp = float(mean_ntp.pow(2).sum().item() / max(var_ntp, 1e-12))
    norm_ratio = float(mean_kl.norm().item() / max(mean_ntp.norm().item(), 1e-12))

    return {
        "cos_mean_grad": cos_mean,
        "cos_batch_mean": cos_batch_mean,
        "cos_batch_std": cos_batch_std,
        "var_ratio_ntp_over_kl": var_ratio,
        "snr_kl": snr_kl,
        "snr_ntp": snr_ntp,
        "norm_ratio_kl_over_ntp": norm_ratio,
    }


async def main():
    t0 = time.time()
    tok = get_tokenizer()
    domain_seqs = load_domain_eval_batches(tok, seq_len=1024, n_per_domain=24)

    hc = torch.load(ARTIFACTS / "head_clustering_g8.pt", map_location="cpu", weights_only=False)
    perms = hc["perms"]
    ck = torch.load(ARTIFACTS / "best_stage2_surgery.pt", map_location="cpu", weights_only=True)

    print("Loading Caiyun-AI/LoomPythia-2.8B + Stage 2 best checkpoint...", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        "Caiyun-AI/LoomPythia-2.8B", trust_remote_code=True, dtype=torch.bfloat16
    ).cuda().eval()
    permute_loompythia_heads(base_model, perms)
    inject_lora_on_attention(base_model, rank=16, alpha=32.0)

    wrapper = BlockRecurrentTPALoomPythia(
        base_model, chunk_size=128, n_trunk_layers=28, n_kv_groups=8, rank_k=16, rank_v=16
    )
    wrapper.tpa_writer.float()
    wrapper.tpa_writer.load_state_dict(ck["tpa_writer"])

    for p in wrapper.base_model.parameters():
        p.requires_grad = False
    lora_params = []
    for k, v in wrapper.base_model.named_parameters():
        if k in ck["lora"]:
            v.data = ck["lora"][k].to(device=v.device, dtype=torch.float32)
            v.requires_grad = True
            lora_params.append(v)
    tpa_params = list(wrapper.tpa_writer.parameters())
    for p in tpa_params:
        p.requires_grad = True

    device = torch.device("cuda")
    W = wrapper.chunk_size
    n_grad_batches = 8  # 8 microbatches x B=2 = 16 seqs = 16,384 tokens per domain for grad alignment
    grad_bs = 2

    all_results = {}
    table_rows = []

    for dom_name, seqs in domain_seqs.items():
        print(f"\n=== Domain: {dom_name} (n={len(seqs)} seqs, T={seqs.shape[1]}) ===", flush=True)
        # --- Statistics 2, 3, 4: Token-level forward stats over all 24 seqs ---
        wrapper.eval()
        l_t_list, l_swa_list, l_s_list, h_t_list, kl_list = [], [], [], [], []
        for s_idx in tqdm(range(0, len(seqs), 2), desc=f"Stats234-{dom_name}"):
            batch = seqs[s_idx : s_idx + 2].to(device)
            targets = batch[:, 1:]
            with torch.no_grad():
                with disable_lora(wrapper.base_model):
                    z_t = wrapper.base_model(input_ids=batch, use_cache=False).logits  # FP32 [B, T, V]
                    _, l_swa = wrapper.forward_logits_and_loss(batch, mode="swa", return_per_pos=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z_s, l_s = wrapper.forward_logits_and_loss(batch, mode="tpa_recurrent", return_per_pos=True)

                # Slice to t >= W (index W-1 .. T-2 predicting tokens W .. T-1)
                zt_g = z_t[:, W - 1 : -1].float()
                zs_g = z_s[:, W - 1 : -1].float()
                tgt_g = targets[:, W - 1 :]

                log_pt = F.log_softmax(zt_g, dim=-1)
                pt = log_pt.exp()
                log_ps = F.log_softmax(zs_g, dim=-1)

                l_t_g = F.nll_loss(log_pt.transpose(1, 2), tgt_g, reduction="none")  # [B, T-W]
                h_t_g = -(pt * log_pt).sum(dim=-1)
                kl_g = (pt * (log_pt - log_ps)).sum(dim=-1)

                l_t_list.append(l_t_g.cpu())
                l_swa_list.append(l_swa[:, W - 1 :].float().cpu())
                l_s_list.append(l_s[:, W - 1 :].float().cpu())
                h_t_list.append(h_t_g.cpu())
                kl_list.append(kl_g.cpu())

        lt = torch.cat(l_t_list, dim=0).reshape(-1).numpy()
        lswa = torch.cat(l_swa_list, dim=0).reshape(-1).numpy()
        ls = torch.cat(l_s_list, dim=0).reshape(-1).numpy()
        ht = torch.cat(h_t_list, dim=0).reshape(-1).numpy()
        kl_arr = torch.cat(kl_list, dim=0).reshape(-1).numpy()

        delta = ls - lt  # > 0 means teacher beats student; < 0 means student beats teacher
        swa_adv = lswa - lt  # > 0 means long-range context genuinely helps teacher

        mean_lt = float(lt.mean())
        mean_lswa = float(lswa.mean())
        mean_ls = float(ls.mean())
        mean_ht = float(ht.mean())
        mean_kl = float(kl_arr.mean())
        swa_gap = mean_lswa - mean_lt
        excess_ce = mean_ls - mean_lt
        rec_pct = float(100.0 * (mean_lswa - mean_ls) / max(swa_gap, 1e-8))

        frac_t_better = float((delta > 0).mean())
        frac_s_better = float((delta < 0).mean())
        pos_mass = float(np.maximum(delta, 0.0).mean())
        neg_mass = float(np.maximum(-delta, 0.0).mean())

        # Tail concentration of teacher-ahead gap
        order = np.argsort(-delta)
        n_tok = len(delta)
        top10_pos_share = float(np.maximum(delta[order[: int(0.10 * n_tok)]], 0.0).sum() / max(np.maximum(delta, 0.0).sum(), 1e-12))
        top5_pos_share = float(np.maximum(delta[order[: int(0.05 * n_tok)]], 0.0).sum() / max(np.maximum(delta, 0.0).sum(), 1e-12))
        top10_net_share = float(delta[order[: int(0.10 * n_tok)]].sum() / max(delta.sum(), 1e-12))

        lr_mask = swa_adv > 0.1
        lr_frac = float(lr_mask.mean())
        lr_gap_share = float(delta[lr_mask].sum() / max(delta.sum(), 1e-12))
        lr_kl_mean = float(kl_arr[lr_mask].mean()) if lr_mask.any() else 0.0
        non_lr_kl_mean = float(kl_arr[~lr_mask].mean()) if (~lr_mask).any() else 0.0

        kl_on_s_better = float(kl_arr[delta < 0].mean()) if (delta < 0).any() else 0.0
        kl_share_on_s_better = float(kl_arr[delta < 0].sum() / max(kl_arr.sum(), 1e-12))
        kl_to_excess_ratio = float(mean_kl / max(excess_ce, 1e-6))

        # --- Statistic 1: Gradient alignment (Uniform KL vs NTP, and Selective KL vs NTP) ---
        wrapper.train()
        g_tpa_kl, g_tpa_ntp, g_tpa_sel = [], [], []
        g_lora_kl, g_lora_ntp, g_lora_sel = [], [], []

        for mb in tqdm(range(n_grad_batches), desc=f"Stat1-Grad-{dom_name}"):
            batch = seqs[mb * grad_bs : (mb + 1) * grad_bs].to(device)
            targets = batch[:, 1:]

            with torch.no_grad(), disable_lora(wrapper.base_model):
                z_t = wrapper.base_model(input_ids=batch, use_cache=False).logits
                _, l_swa_b = wrapper.forward_logits_and_loss(batch, mode="swa", return_per_pos=True)
                zt_g = z_t[:, W - 1 : -1].float()
                log_pt = F.log_softmax(zt_g, dim=-1)
                pt = log_pt.exp()
                lt_b = F.nll_loss(log_pt.transpose(1, 2), targets[:, W - 1 :], reduction="none")
                lswa_g = l_swa_b[:, W - 1 :].float()

            # 1a. Pure NTP gradient on t >= 128
            wrapper.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z_s, per_pos = wrapper.forward_logits_and_loss(batch, mode="tpa_recurrent", return_per_pos=True)
            ntp_loss = per_pos[:, W - 1 :].mean()
            ntp_loss.backward()
            g_tpa_ntp.append(_flatten_grads(tpa_params).cpu())
            g_lora_ntp.append(_flatten_grads(lora_params).cpu())

            # 1b. Uniform KL gradient on t >= 128
            wrapper.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z_s2, per_pos2 = wrapper.forward_logits_and_loss(batch, mode="tpa_recurrent", return_per_pos=True)
            s_logp = F.log_softmax(z_s2[:, W - 1 : -1].float(), dim=-1)
            kl_loss = F.kl_div(s_logp, pt, reduction="batchmean") / s_logp.shape[1]
            kl_loss.backward()
            g_tpa_kl.append(_flatten_grads(tpa_params).cpu())
            g_lora_kl.append(_flatten_grads(lora_params).cpu())

            # 1c. Selective KL gradient (only where teacher beats SWA-128 by >0.1 AND beats student)
            wrapper.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z_s3, per_pos3 = wrapper.forward_logits_and_loss(batch, mode="tpa_recurrent", return_per_pos=True)
            ls_g_det = per_pos3[:, W - 1 :].detach().float()
            sel_mask = ((lswa_g - lt_b) > 0.1) & (ls_g_det > lt_b)
            s_logp3 = F.log_softmax(z_s3[:, W - 1 : -1].float(), dim=-1)
            kl_tok = (pt * (log_pt - s_logp3)).sum(dim=-1)
            sel_kl_loss = (kl_tok * sel_mask.float()).sum() / sel_mask.float().sum().clamp(min=1.0)
            sel_kl_loss.backward()
            g_tpa_sel.append(_flatten_grads(tpa_params).cpu())
            g_lora_sel.append(_flatten_grads(lora_params).cpu())

        wrapper.zero_grad(set_to_none=True)
        st_tpa_kl = _grad_stats(g_tpa_kl, g_tpa_ntp)
        st_lora_kl = _grad_stats(g_lora_kl, g_lora_ntp)
        st_tpa_sel = _grad_stats(g_tpa_sel, g_tpa_ntp)
        st_lora_sel = _grad_stats(g_lora_sel, g_lora_ntp)

        dom_res = {
            "domain": dom_name,
            "n_seqs": int(len(seqs)),
            "teacher_loss_ge128": mean_lt,
            "teacher_ppl_ge128": float(math.exp(mean_lt)),
            "teacher_entropy_ge128": mean_ht,
            "swa_loss_ge128": mean_lswa,
            "swa_long_range_gap": swa_gap,
            "student_loss_ge128": mean_ls,
            "student_ppl_ge128": float(math.exp(mean_ls)),
            "excess_ce_ge128": excess_ce,
            "gap_recovered_pct": rec_pct,
            "mean_kl_ge128": mean_kl,
            "kl_to_excess_ce_ratio": kl_to_excess_ratio,
            "frac_teacher_better": frac_t_better,
            "frac_student_better": frac_s_better,
            "pos_mass_teacher_ahead": pos_mass,
            "neg_mass_student_ahead": neg_mass,
            "top10_pos_mass_share": top10_pos_share,
            "top5_pos_mass_share": top5_pos_share,
            "top10_net_gap_share": top10_net_share,
            "long_range_tok_frac": lr_frac,
            "long_range_tok_gap_share": lr_gap_share,
            "kl_on_student_better_toks": kl_on_s_better,
            "kl_share_on_student_better": kl_share_on_s_better,
            "tpa_cos_kl_ntp": st_tpa_kl["cos_mean_grad"],
            "lora_cos_kl_ntp": st_lora_kl["cos_mean_grad"],
            "tpa_cos_selkl_ntp": st_tpa_sel["cos_mean_grad"],
            "lora_cos_selkl_ntp": st_lora_sel["cos_mean_grad"],
            "tpa_var_ratio_ntp_over_kl": st_tpa_kl["var_ratio_ntp_over_kl"],
            "lora_var_ratio_ntp_over_kl": st_lora_kl["var_ratio_ntp_over_kl"],
            "tpa_snr_kl": st_tpa_kl["snr_kl"],
            "tpa_snr_ntp": st_tpa_kl["snr_ntp"],
            "lora_snr_kl": st_lora_kl["snr_kl"],
            "lora_snr_ntp": st_lora_kl["snr_ntp"],
        }
        all_results[dom_name] = {
            **dom_res,
            "grad_detail": {
                "tpa_uniform_kl": st_tpa_kl,
                "lora_uniform_kl": st_lora_kl,
                "tpa_selective_kl": st_tpa_sel,
                "lora_selective_kl": st_lora_sel,
            },
            "delta_quantiles": {
                str(q): float(np.quantile(delta, q)) for q in [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
            },
        }
        table_rows.append(dom_res)

        print(
            f"  [Stat3&4] L_T={mean_lt:.4f} (H={mean_ht:.2f}) | L_SWA={mean_lswa:.4f} (gap={swa_gap:.4f}) | "
            f"L_S={mean_ls:.4f} (rec={rec_pct:.1f}%) | excess_CE={excess_ce:.4f} | KL={mean_kl:.4f} (KL/dCE={kl_to_excess_ratio:.2f}x)",
            flush=True,
        )
        print(
            f"  [Stat2]   T>S={frac_t_better*100:.1f}% (+{pos_mass:.4f}) vs S>T={frac_s_better*100:.1f}% (-{neg_mass:.4f}) | "
            f"top10% pos share={top10_pos_share*100:.1f}% | LR-toks ({lr_frac*100:.1f}%) hold {lr_gap_share*100:.1f}% of net gap | "
            f"KL wasted on S>T={kl_share_on_s_better*100:.1f}%",
            flush=True,
        )
        print(
            f"  [Stat1]   cos(KL,NTP): TPA={st_tpa_kl['cos_mean_grad']:.3f}, LoRA={st_lora_kl['cos_mean_grad']:.3f} | "
            f"cos(SelKL,NTP): TPA={st_tpa_sel['cos_mean_grad']:.3f}, LoRA={st_lora_sel['cos_mean_grad']:.3f} | "
            f"Var(NTP)/Var(KL): TPA={st_tpa_kl['var_ratio_ntp_over_kl']:.2f}x, LoRA={st_lora_kl['var_ratio_ntp_over_kl']:.2f}x",
            flush=True,
        )

    tbl = qualia.table(
        "loompythia_kl_diagnostics",
        title="Stage 2 KL vs NTP diagnostics across four domains",
        replace_own=True,
    )
    receipt = await tbl.write(table_rows, row_ids=[r["domain"] for r in table_rows])
    await tbl.flush()

    summary = {
        "table_id": receipt["table_id"],
        "elapsed_s": round(time.time() - t0, 1),
        "domains": all_results,
    }
    (ARTIFACTS / "kl_diagnostics.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDone in {summary['elapsed_s']}s | table_id={receipt['table_id']} | saved preflight/artifacts/kl_diagnostics.json", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
