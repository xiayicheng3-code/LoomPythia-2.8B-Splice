"""End-to-end Stage 1b (Frozen Recurrent Warm-Start) + Stage 2 (LoRA + TPA Chunk-128 BPTT) runner.

Streams live training & validation metrics to `qualia.table("loompythia_tpa_training")`
and writes milestone evaluation rows to `qualia.table("loompythia_tpa_preflight")`.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["HF_HOME"] = "/home/user/.cache/huggingface"

import qualia
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM

from splice.data_utils import build_or_load_long_doc_splits, get_tokenizer, make_passkey_probe
from splice.eval_utils import evaluate_lm_per_position, evaluate_passkey_probe
from splice.loom_tpa_surgery import (
    BlockRecurrentTPALoomPythia,
    LoRALinear,
    disable_lora,
    inject_lora_on_attention,
    permute_loompythia_heads,
)

ARTIFACTS = Path("preflight/artifacts")
ARTIFACTS.mkdir(parents=True, exist_ok=True)


def cosine_lr(step: int, total_steps: int, warmup_steps: int, peak_lr: float, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = min(max(float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)), 0.0), 1.0)
    return peak_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


async def main():
    t_global = time.time()
    tok = get_tokenizer()
    splits = build_or_load_long_doc_splits(seq_len=1024, n_val=64, n_calib=16, n_train=1024)
    probes = make_passkey_probe(tok, splits["val"], n_samples=32, seq_len=1024)

    hc = torch.load(ARTIFACTS / "head_clustering_g8.pt", map_location="cpu", weights_only=False)
    perms = hc["perms"]

    print("Loading Caiyun-AI/LoomPythia-2.8B in bf16...")
    base_model = AutoModelForCausalLM.from_pretrained(
        "Caiyun-AI/LoomPythia-2.8B", trust_remote_code=True, dtype=torch.bfloat16
    ).cuda().eval()
    permute_loompythia_heads(base_model, perms)

    wrapper = BlockRecurrentTPALoomPythia(
        base_model, chunk_size=128, n_trunk_layers=28, n_kv_groups=8, rank_k=16, rank_v=16
    )
    wrapper.tpa_writer.load_state_dict(
        torch.load(ARTIFACTS / "tpa_writer_stage1a.pt", map_location="cuda", weights_only=True)
    )
    device = torch.device("cuda")
    W = wrapper.chunk_size
    n_train = len(splits["train"])

    # Live training trajectory table
    train_tbl = qualia.table(
        "loompythia_tpa_training",
        title="Block-recurrent TPA surgery training and validation curve",
        replace_own=True,
    )
    preflight_tbl = qualia.table("loompythia_tpa_preflight")

    # =========================================================================
    # Stage 1b: Frozen-backbone Chunk-128 Recurrent Warm-Start (40 steps, 164K tok)
    # =========================================================================
    s1b_steps = 40
    batch_size = 2
    grad_accum = 2
    lr_s1b = 4e-4
    kl_w_s1b = 0.7

    for p in wrapper.base_model.parameters():
        p.requires_grad = False
    wrapper.tpa_writer.float()
    for p in wrapper.tpa_writer.parameters():
        p.requires_grad = True
    opt1 = torch.optim.AdamW(wrapper.tpa_writer.parameters(), lr=lr_s1b, weight_decay=0.01, betas=(0.9, 0.95))

    rng1 = torch.Generator().manual_seed(101)
    global_step = 0
    history_all = []

    # Step 0 evaluation before Stage 1b (Stage 1a endpoint)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ev0 = evaluate_lm_per_position(wrapper, splits["val"][:32], mode="tpa_recurrent", batch_size=2)
    rec0 = {
        "global_step": 0,
        "stage": "stage1b_warmup",
        "train_loss": float("nan"),
        "train_ntp_ge128": float("nan"),
        "train_kl_ge128": float("nan"),
        "val_loss_all": float(ev0["loss_all"]),
        "val_loss_ge128": float(ev0["loss_global_ge128"]),
        "grad_norm": 0.0,
        "lr": lr_s1b,
        "elapsed_min": 0.0,
    }
    receipt_tr = await train_tbl.write([rec0])
    await train_tbl.flush()
    print(f"Live training table_id={receipt_tr['table_id']} | Step 0 val_ge128={ev0['loss_global_ge128']:.4f}", flush=True)

    pbar1 = tqdm(range(s1b_steps), desc="Stage1b-Warmup")
    for step in pbar1:
        global_step += 1
        wrapper.train()
        wrapper.base_model.eval()
        cur_lr = cosine_lr(step, s1b_steps, warmup_steps=5, peak_lr=lr_s1b)
        for pg in opt1.param_groups:
            pg["lr"] = cur_lr

        opt1.zero_grad(set_to_none=True)
        tot_loss, tot_ntp, tot_kl = 0.0, 0.0, 0.0
        for _ in range(grad_accum):
            idx = torch.randint(0, n_train, (batch_size,), generator=rng1)
            batch = splits["train"][idx].to(device)
            with torch.no_grad():
                t_logits = wrapper.base_model(input_ids=batch, use_cache=False).logits
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_logits, per_pos = wrapper.forward_logits_and_loss(
                    batch, mode="tpa_recurrent", return_per_pos=True
                )
            ntp_g = per_pos[:, W - 1 :].mean()
            s_logp = F.log_softmax(s_logits[:, W - 1 : -1].float(), dim=-1)
            t_prob = F.softmax(t_logits[:, W - 1 : -1].float(), dim=-1)
            kl_g = F.kl_div(s_logp, t_prob, reduction="batchmean") / s_logp.shape[1]
            loss = ((1.0 - kl_w_s1b) * ntp_g + kl_w_s1b * kl_g) / grad_accum
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at Stage 1b step {step+1}: {loss.item()}")
            loss.backward()
            tot_loss += loss.item()
            tot_ntp += ntp_g.item() / grad_accum
            tot_kl += kl_g.item() / grad_accum

        gnorm = float(torch.nn.utils.clip_grad_norm_(wrapper.tpa_writer.parameters(), 1.0).item())
        opt1.step()

        val_all, val_g = float("nan"), float("nan")
        if (step + 1) % 20 == 0 or step == s1b_steps - 1:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ev = evaluate_lm_per_position(wrapper, splits["val"][:32], mode="tpa_recurrent", batch_size=2)
            val_all, val_g = float(ev["loss_all"]), float(ev["loss_global_ge128"])
            pbar1.set_postfix(ntp=f"{tot_ntp:.3f}", kl=f"{tot_kl:.3f}", val_g=f"{val_g:.4f}")
        else:
            pbar1.set_postfix(ntp=f"{tot_ntp:.3f}", kl=f"{tot_kl:.3f}", gn=f"{gnorm:.2f}")

        rec = {
            "global_step": global_step,
            "stage": "stage1b_warmup",
            "train_loss": float(tot_loss),
            "train_ntp_ge128": float(tot_ntp),
            "train_kl_ge128": float(tot_kl),
            "val_loss_all": val_all,
            "val_loss_ge128": val_g,
            "grad_norm": gnorm,
            "lr": float(cur_lr),
            "elapsed_min": round((time.time() - t_global) / 60.0, 2),
        }
        history_all.append(rec)
        await train_tbl.write([rec])
        if (step + 1) % 10 == 0:
            await train_tbl.flush()

    torch.save(wrapper.tpa_writer.state_dict(), ARTIFACTS / "tpa_writer_stage1b.pt")

    # Full 64-seq val + 16-sample passkey eval after Stage 1b
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        res_s1b = evaluate_lm_per_position(wrapper, splits["val"], mode="tpa_recurrent", batch_size=2)
        pk_s1b = evaluate_passkey_probe(wrapper, tok, probes[:16], mode="tpa_recurrent")
    print(
        f"\n[Stage 1b Done] val_all={res_s1b['loss_all']:.4f} (PPL {res_s1b['ppl_all']:.2f}) | "
        f"<128={res_s1b['loss_local_lt128']:.4f} | >=128={res_s1b['loss_global_ge128']:.4f} "
        f"(PPL {res_s1b['ppl_global_ge128']:.2f}) | passkey={pk_s1b['passkey_exact_acc']*100:.1f}% "
        f"(nll={pk_s1b['passkey_mean_nll']:.3f})",
        flush=True,
    )
    await preflight_tbl.write(
        [{
            "variant": "tpa_stage1b_frozen_warmup",
            "stage": "stage1b_warmup",
            "loss_all": res_s1b["loss_all"],
            "ppl_all": res_s1b["ppl_all"],
            "loss_lt128": res_s1b["loss_local_lt128"],
            "loss_ge128": res_s1b["loss_global_ge128"],
            "ppl_ge128": res_s1b["ppl_global_ge128"],
            "kv_floats_per_tok": 11072,
            "kv_compression": round(184320 / 11072, 2),
            "passkey_acc": pk_s1b["passkey_exact_acc"],
            "passkey_nll": pk_s1b["passkey_mean_nll"],
        }],
        row_ids=["tpa_stage1b_frozen_warmup"],
    )

    # =========================================================================
    # Stage 2: End-to-End Chunk-128 Recurrent LoRA + TPA Post-Training (160 steps, 655K tok)
    # Uses exact online Full-LoomPythia teacher KL via `disable_lora()` (0 extra VRAM!)
    # =========================================================================
    s2_steps = 160
    lr_tpa = 2.5e-4
    lr_lora = 1.5e-4
    kl_w_s2 = 0.5

    n_lora = inject_lora_on_attention(wrapper.base_model, rank=16, alpha=32.0)
    lora_params = []
    for m in wrapper.base_model.modules():
        if isinstance(m, LoRALinear):
            m.lora_A.data = m.lora_A.data.float()
            m.lora_B.data = m.lora_B.data.float()
            m.lora_A.requires_grad = True
            m.lora_B.requires_grad = True
            lora_params.extend([m.lora_A, m.lora_B])
    tpa_params = list(wrapper.tpa_writer.parameters())
    print(
        f"\nStarting Stage 2: {s2_steps} steps ({s2_steps * batch_size * grad_accum * 1024 / 1e3:.0f}K tok) | "
        f"TPA={sum(p.numel() for p in tpa_params)/1e6:.2f}M + LoRA={n_lora/1e6:.2f}M trainable",
        flush=True,
    )

    opt2 = torch.optim.AdamW(
        [
            {"params": tpa_params, "lr": lr_tpa, "weight_decay": 0.01},
            {"params": lora_params, "lr": lr_lora, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )

    rng2 = torch.Generator().manual_seed(202)
    best_val_g = res_s1b["loss_global_ge128"]
    best_step = global_step

    pbar2 = tqdm(range(s2_steps), desc="Stage2-LoRA+TPA")
    for step in pbar2:
        global_step += 1
        wrapper.train()
        lr_mult = cosine_lr(step, s2_steps, warmup_steps=16, peak_lr=1.0, min_ratio=0.1)
        opt2.param_groups[0]["lr"] = lr_tpa * lr_mult
        opt2.param_groups[1]["lr"] = lr_lora * lr_mult

        opt2.zero_grad(set_to_none=True)
        tot_loss, tot_ntp, tot_kl = 0.0, 0.0, 0.0
        for _ in range(grad_accum):
            idx = torch.randint(0, n_train, (batch_size,), generator=rng2)
            batch = splits["train"][idx].to(device)
            # Exact frozen pretrained Full-LoomPythia teacher logits (0 extra VRAM!)
            with torch.no_grad(), disable_lora(wrapper.base_model):
                t_logits = wrapper.base_model(input_ids=batch, use_cache=False).logits
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_logits, per_pos = wrapper.forward_logits_and_loss(
                    batch, mode="tpa_recurrent", return_per_pos=True
                )
            ntp_all = per_pos.mean()
            ntp_g = per_pos[:, W - 1 :].mean()
            s_logp = F.log_softmax(s_logits[:, W - 1 : -1].float(), dim=-1)
            t_prob = F.softmax(t_logits[:, W - 1 : -1].float(), dim=-1)
            kl_g = F.kl_div(s_logp, t_prob, reduction="batchmean") / s_logp.shape[1]
            # Preserve local prefix (<128) while heavily driving long-range (>=128) recovery
            loss = ((1.0 - kl_w_s2) * (0.3 * ntp_all + 0.7 * ntp_g) + kl_w_s2 * kl_g) / grad_accum
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at Stage 2 step {step+1}: {loss.item()}")
            loss.backward()
            tot_loss += loss.item()
            tot_ntp += ntp_g.item() / grad_accum
            tot_kl += kl_g.item() / grad_accum

        gnorm = float(torch.nn.utils.clip_grad_norm_(tpa_params + lora_params, 1.0).item())
        opt2.step()

        val_all, val_g = float("nan"), float("nan")
        if (step + 1) % 20 == 0 or step == s2_steps - 1:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ev = evaluate_lm_per_position(wrapper, splits["val"][:32], mode="tpa_recurrent", batch_size=2)
            val_all, val_g = float(ev["loss_all"]), float(ev["loss_global_ge128"])
            if val_g < best_val_g:
                best_val_g = val_g
                best_step = global_step
                torch.save(
                    {
                        "tpa_writer": wrapper.tpa_writer.state_dict(),
                        "lora": {
                            k: v.detach().cpu()
                            for k, v in wrapper.base_model.named_parameters()
                            if v.requires_grad
                        },
                        "global_step": global_step,
                        "val_loss_ge128": best_val_g,
                    },
                    ARTIFACTS / "best_stage2_surgery.pt",
                )
            pbar2.set_postfix(ntp=f"{tot_ntp:.3f}", kl=f"{tot_kl:.3f}", val_g=f"{val_g:.4f}", best=f"{best_val_g:.4f}")
        else:
            pbar2.set_postfix(ntp=f"{tot_ntp:.3f}", kl=f"{tot_kl:.3f}", gn=f"{gnorm:.2f}")

        rec = {
            "global_step": global_step,
            "stage": "stage2_lora_tpa",
            "train_loss": float(tot_loss),
            "train_ntp_ge128": float(tot_ntp),
            "train_kl_ge128": float(tot_kl),
            "val_loss_all": val_all,
            "val_loss_ge128": val_g,
            "grad_norm": gnorm,
            "lr": float(opt2.param_groups[0]["lr"]),
            "elapsed_min": round((time.time() - t_global) / 60.0, 2),
        }
        history_all.append(rec)
        await train_tbl.write([rec])
        if (step + 1) % 10 == 0:
            await train_tbl.flush()

    await train_tbl.flush()

    # Load best Stage 2 checkpoint if saved, then run full 64-seq val + 32-sample passkey eval
    ckpt_path = ARTIFACTS / "best_stage2_surgery.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cuda", weights_only=True)
        wrapper.tpa_writer.load_state_dict(ck["tpa_writer"])
        with torch.no_grad():
            for k, v in wrapper.base_model.named_parameters():
                if k in ck["lora"]:
                    v.data.copy_(ck["lora"][k].to(v.device, dtype=v.dtype))
        print(f"Loaded best Stage 2 checkpoint from global_step={ck['global_step']} (val32_ge128={ck['val_loss_ge128']:.4f})")

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        res_s2 = evaluate_lm_per_position(wrapper, splits["val"], mode="tpa_recurrent", batch_size=2)
        pk_s2 = evaluate_passkey_probe(wrapper, tok, probes[:32], mode="tpa_recurrent")

    print(
        f"\n[Stage 2 Final Eval (n=64 val, n=32 passkey)] "
        f"all={res_s2['loss_all']:.4f} (PPL {res_s2['ppl_all']:.2f}) | "
        f"<128={res_s2['loss_local_lt128']:.4f} | >=128={res_s2['loss_global_ge128']:.4f} "
        f"(PPL {res_s2['ppl_global_ge128']:.2f}) | "
        f"passkey={pk_s2['passkey_exact_acc']*100:.1f}% ({pk_s2['passkey_hits']}/{pk_s2['passkey_total']}, nll={pk_s2['passkey_mean_nll']:.3f})",
        flush=True,
    )
    print("Passkey examples:", pk_s2["examples"], flush=True)

    await preflight_tbl.write(
        [{
            "variant": "tpa_stage2_lora_recurrent",
            "stage": "stage2_lora_tpa",
            "loss_all": res_s2["loss_all"],
            "ppl_all": res_s2["ppl_all"],
            "loss_lt128": res_s2["loss_local_lt128"],
            "loss_ge128": res_s2["loss_global_ge128"],
            "ppl_ge128": res_s2["ppl_global_ge128"],
            "kv_floats_per_tok": 11072,
            "kv_compression": round(184320 / 11072, 2),
            "passkey_acc": pk_s2["passkey_exact_acc"],
            "passkey_nll": pk_s2["passkey_mean_nll"],
        }],
        row_ids=["tpa_stage2_lora_recurrent"],
    )
    await preflight_tbl.flush()

    summary = {
        "train_table_id": receipt_tr["table_id"],
        "stage1b_eval": res_s1b,
        "stage1b_passkey": pk_s1b,
        "stage2_eval": res_s2,
        "stage2_passkey": pk_s2,
        "best_step": best_step,
        "total_elapsed_min": round((time.time() - t_global) / 60.0, 2),
        "history": history_all,
    }
    (ARTIFACTS / "training_eval_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved full summary to {ARTIFACTS / 'training_eval_summary.json'} ({summary['total_elapsed_min']} min total)")


if __name__ == "__main__":
    asyncio.run(main())
