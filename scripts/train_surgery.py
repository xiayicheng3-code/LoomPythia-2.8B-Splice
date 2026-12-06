"""Stage-1 Frozen Warm-Start (KV Distillation + Recurrent KL/NTP) and Stage-2 LoRA+TPA Post-Training."""

from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm

from splice.eval_utils import evaluate_lm_per_position
from splice.loom_tpa_surgery import (
    BlockRecurrentTPALoomPythia,
    inject_lora_on_attention,
)


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, peak_lr: float, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(max(prog, 0.0), 1.0)
    return peak_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def run_stage1_kv_distill(
    wrapper: BlockRecurrentTPALoomPythia,
    train_seqs: torch.Tensor,
    n_steps: int = 160,
    batch_size: int = 2,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    log_every: int = 20,
    seed: int = 42,
    label: str = "clustered",
) -> Dict[str, object]:
    """Stage 1a: Freeze backbone and fit LoomTPAGlobalKVWriter directly to group-averaged
    pretrained (K, V) from post-trunk (x_trunk, M_trunk).

    Fast (~1-2 min on L4) and directly tests how well rank-16 MRead TPA reconstructs
    all 32 layers' K and V under the current head grouping.
    """
    device = next(wrapper.base_model.parameters()).device
    for p in wrapper.base_model.parameters():
        p.requires_grad = False
    for p in wrapper.tpa_writer.parameters():
        p.requires_grad = True

    # Keep TPA writer master weights in FP32 for clean AdamW precision, cast inputs/outputs cleanly
    wrapper.tpa_writer.float()
    opt = torch.optim.AdamW(wrapper.tpa_writer.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))

    rotary = wrapper.base_model.model.layers[0].loom_mha.rotary
    H_kv = wrapper.n_kv_groups
    d = wrapper.cfg.head_dim
    g_sz = wrapper.cfg.num_attention_heads // H_kv

    rng = torch.Generator().manual_seed(seed)
    n_train = len(train_seqs)
    history = []
    t0 = time.time()

    wrapper.base_model.eval()
    wrapper.tpa_writer.train()

    pbar = tqdm(range(n_steps), desc=f"Stage1a-KV-{label}")
    for step in pbar:
        cur_lr = _cosine_lr(step, n_steps, warmup_steps=max(10, n_steps // 10), peak_lr=lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        idx = torch.randint(0, n_train, (batch_size,), generator=rng)
        batch = train_seqs[idx].to(device)
        B, T = batch.shape
        pos = torch.arange(T, device=device)[None].expand(B, T)
        rope_f32 = rotary.table(pos, torch.float32)

        with torch.no_grad():
            x_tr, M_tr, k_all, v_all, _ = wrapper.extract_teacher_kv_and_trunk(batch)
            # Group-averaged target KV under current head order: [B, L, H_kv, T, dim]
            k_tgt = k_all.float().view(B, wrapper.n_layers, H_kv, g_sz, T, -1).mean(dim=3)
            v_tgt = v_all.float().view(B, wrapper.n_layers, H_kv, g_sz, T, -1).mean(dim=3)
            x_tr_f = x_tr.float()
            M_tr_f = M_tr.float()

        opt.zero_grad(set_to_none=True)
        k_pred, v_pred = wrapper.tpa_writer(x_tr_f, M_tr_f, rope_f32)

        # Separate relative MSE for K_sem (80d), K_rot (20d), and V (80d) so all three match cleanly
        ksem_err = (k_pred[..., :d] - k_tgt[..., :d]).pow(2).sum() / (k_tgt[..., :d].pow(2).sum() + 1e-8)
        krot_err = (k_pred[..., d:] - k_tgt[..., d:]).pow(2).sum() / (k_tgt[..., d:].pow(2).sum() + 1e-8)
        v_err = (v_pred - v_tgt).pow(2).sum() / (v_tgt.pow(2).sum() + 1e-8)
        loss = ksem_err + 0.5 * krot_err + v_err
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wrapper.tpa_writer.parameters(), 1.0)
        opt.step()

        r2_ksem = 1.0 - ksem_err.item()
        r2_krot = 1.0 - krot_err.item()
        r2_v = 1.0 - v_err.item()
        if (step + 1) % log_every == 0 or step == 0 or step == n_steps - 1:
            rec = {
                "step": step + 1,
                "loss": float(loss.item()),
                "r2_ksem": float(r2_ksem),
                "r2_krot": float(r2_krot),
                "r2_v": float(r2_v),
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            pbar.set_postfix(r2_v=f"{r2_v:.3f}", r2_ks=f"{r2_ksem:.3f}", r2_kr=f"{r2_krot:.3f}")

    # Cast TPA writer back to model bf16 for fast inference/eval
    wrapper.tpa_writer.to(dtype=next(wrapper.base_model.parameters()).dtype)
    return {
        "label": label,
        "final_r2_ksem": history[-1]["r2_ksem"],
        "final_r2_krot": history[-1]["r2_krot"],
        "final_r2_v": history[-1]["r2_v"],
        "elapsed_s": round(time.time() - t0, 1),
        "history": history,
    }


def run_stage1b_recurrent_warmup(
    wrapper: BlockRecurrentTPALoomPythia,
    train_seqs: torch.Tensor,
    val_seqs: torch.Tensor,
    n_steps: int = 80,
    batch_size: int = 1,
    grad_accum: int = 4,
    lr: float = 4e-4,
    kl_weight: float = 0.5,
    eval_every: int = 40,
    seed: int = 101,
    on_log: Optional[Callable[[Dict[str, object]], None]] = None,
) -> Dict[str, object]:
    """Stage 1b: Keep backbone frozen and train LoomTPAGlobalKVWriter end-to-end through
    exact Chunk-128 recurrence using NTP + teacher-logit KL on positions t >= 128.
    """
    device = next(wrapper.base_model.parameters()).device
    base_dtype = next(wrapper.base_model.parameters()).dtype
    for p in wrapper.base_model.parameters():
        p.requires_grad = False
    for p in wrapper.tpa_writer.parameters():
        p.requires_grad = True
    wrapper.tpa_writer.to(dtype=base_dtype)

    # Keep FP32 master optimizer state via standard AdamW on bf16 params or cast TPA to fp32?
    # Note: TPA writer runs in bf16 inside chunk loop; use standard AdamW with fp32 wrapper or bf16+eps.
    # Better: keep TPA writer params in fp32 and cast output in forward? Let's keep fp32 params via autocast!
    wrapper.tpa_writer.float()
    opt = torch.optim.AdamW(wrapper.tpa_writer.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))

    rng = torch.Generator().manual_seed(seed)
    n_train = len(train_seqs)
    W = wrapper.chunk_size
    history = []
    t0 = time.time()

    pbar = tqdm(range(n_steps), desc="Stage1b-RecWarmup")
    for step in pbar:
        wrapper.train()
        wrapper.base_model.eval()
        cur_lr = _cosine_lr(step, n_steps, warmup_steps=max(8, n_steps // 10), peak_lr=lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        tot_loss, tot_ntp, tot_kl = 0.0, 0.0, 0.0
        for _ in range(grad_accum):
            idx = torch.randint(0, n_train, (batch_size,), generator=rng)
            batch = train_seqs[idx].to(device)
            with torch.no_grad():
                t_logits = wrapper.base_model(input_ids=batch, use_cache=False).logits  # FP32 [B, T, V]

            with torch.amp.autocast("cuda", dtype=base_dtype):
                s_logits, per_pos = wrapper.forward_logits_and_loss(
                    batch, mode="tpa_recurrent", return_per_pos=True
                )
            # Focus loss on t >= W (index >= W-1) where global TPA is active
            ntp_glob = per_pos[:, W - 1 :].mean()
            s_logp = F.log_softmax(s_logits[:, W - 1 : -1].float(), dim=-1)
            t_prob = F.softmax(t_logits[:, W - 1 : -1].float(), dim=-1)
            kl_glob = F.kl_div(s_logp, t_prob, reduction="batchmean") / s_logp.shape[1]
            loss = ((1.0 - kl_weight) * ntp_glob + kl_weight * kl_glob) / grad_accum
            loss.backward()

            tot_loss += loss.item()
            tot_ntp += ntp_glob.item() / grad_accum
            tot_kl += kl_glob.item() / grad_accum

        gnorm = float(torch.nn.utils.clip_grad_norm_(wrapper.tpa_writer.parameters(), 1.0).item())
        opt.step()

        rec = {
            "stage": "stage1b_warmup",
            "step": step + 1,
            "train_loss": float(tot_loss),
            "train_ntp_ge128": float(tot_ntp),
            "train_kl_ge128": float(tot_kl),
            "grad_norm": gnorm,
            "lr": float(cur_lr),
            "val_loss_all": float("nan"),
            "val_loss_ge128": float("nan"),
            "elapsed_s": round(time.time() - t0, 1),
        }
        if (step + 1) % eval_every == 0 or step == n_steps - 1:
            with torch.amp.autocast("cuda", dtype=base_dtype):
                ev = evaluate_lm_per_position(wrapper, val_seqs[:32], mode="tpa_recurrent", batch_size=2)
            rec["val_loss_all"] = ev["loss_all"]
            rec["val_loss_ge128"] = ev["loss_global_ge128"]
            pbar.set_postfix(ntp=f"{tot_ntp:.3f}", kl=f"{tot_kl:.3f}", val_g=f"{ev['loss_global_ge128']:.4f}")
        else:
            pbar.set_postfix(ntp=f"{tot_ntp:.3f}", kl=f"{tot_kl:.3f}")

        history.append(rec)
        if on_log is not None:
            on_log(rec)

    wrapper.tpa_writer.to(dtype=base_dtype)
    return {"history": history, "elapsed_s": round(time.time() - t0, 1)}


def run_stage2_lora_recurrent_posttrain(
    wrapper: BlockRecurrentTPALoomPythia,
    train_seqs: torch.Tensor,
    val_seqs: torch.Tensor,
    n_steps: int = 200,
    batch_size: int = 1,
    grad_accum: int = 4,
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    lr_tpa: float = 2e-4,
    lr_lora: float = 1e-4,
    kl_weight: float = 0.2,
    eval_every: int = 40,
    seed: int = 202,
    save_path: Optional[str] = None,
    on_log: Optional[Callable[[Dict[str, object]], None]] = None,
) -> Dict[str, object]:
    """Stage 2: End-to-end Chunk-128 Recurrent Post-Training with LoRA on attention/port
    projections + unfrozen QKNorm/static ports + LoomTPAGlobalKVWriter.
    """
    device = next(wrapper.base_model.parameters()).device
    base_dtype = next(wrapper.base_model.parameters()).dtype

    # 1. Freeze base model, inject LoRA on attention & port projections
    for p in wrapper.base_model.parameters():
        p.requires_grad = False
    n_lora_params = inject_lora_on_attention(wrapper.base_model, rank=lora_rank, alpha=lora_alpha)

    # Unfreeze lightweight attention scales/norms/static ports so queries co-adapt with global TPA
    extra_params = []
    for layer in wrapper.base_model.model.layers:
        mha = layer.loom_mha
        for attr in ("c_qk", "c_vo", "q_bar_q", "q_bar_k", "q_bar_v", "q_bar_o"):
            p = getattr(mha, attr)
            p.requires_grad = True
            extra_params.append(p)
        for p in list(mha.q_norm.parameters()) + list(mha.k_norm.parameters()):
            p.requires_grad = True
            extra_params.append(p)

    # Keep all trainable params in FP32 master weights under bf16 autocast for zero bf16 step underflow
    lora_params = []
    for m in wrapper.base_model.modules():
        if hasattr(m, "lora_A") and hasattr(m, "lora_B"):
            m.lora_A.data = m.lora_A.data.float()
            m.lora_B.data = m.lora_B.data.float()
            m.lora_A.requires_grad = True
            m.lora_B.requires_grad = True
            lora_params.extend([m.lora_A, m.lora_B])
    for p in extra_params:
        p.data = p.data.float()

    wrapper.tpa_writer.float()
    for p in wrapper.tpa_writer.parameters():
        p.requires_grad = True

    tpa_params = list(wrapper.tpa_writer.parameters())
    total_trainable = sum(p.numel() for p in tpa_params + lora_params + extra_params)
    print(
        f"Stage 2 trainable params: {total_trainable/1e6:.2f}M "
        f"(TPA={sum(p.numel() for p in tpa_params)/1e6:.2f}M, "
        f"LoRA={n_lora_params/1e6:.2f}M, "
        f"Norms/Ports={sum(p.numel() for p in extra_params)/1e6:.2f}M)"
    )

    opt = torch.optim.AdamW(
        [
            {"params": tpa_params, "lr": lr_tpa, "weight_decay": 0.01},
            {"params": lora_params, "lr": lr_lora, "weight_decay": 0.01},
            {"params": extra_params, "lr": lr_lora * 0.5, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )

    rng = torch.Generator().manual_seed(seed)
    n_train = len(train_seqs)
    W = wrapper.chunk_size
    history = []
    best_val_g = float("inf")
    t0 = time.time()

    pbar = tqdm(range(n_steps), desc="Stage2-LoRA+TPA")
    for step in pbar:
        wrapper.train()
        scale_lr = _cosine_lr(step, n_steps, warmup_steps=max(12, n_steps // 10), peak_lr=1.0)
        opt.param_groups[0]["lr"] = lr_tpa * scale_lr
        opt.param_groups[1]["lr"] = lr_lora * scale_lr
        opt.param_groups[2]["lr"] = lr_lora * 0.5 * scale_lr

        opt.zero_grad(set_to_none=True)
        tot_loss, tot_ntp_all, tot_ntp_g, tot_ntp_l = 0.0, 0.0, 0.0, 0.0
        for _ in range(grad_accum):
            idx = torch.randint(0, n_train, (batch_size,), generator=rng)
            batch = train_seqs[idx].to(device)
            with torch.amp.autocast("cuda", dtype=base_dtype):
                s_logits, per_pos = wrapper.forward_logits_and_loss(
                    batch, mode="tpa_recurrent", return_per_pos=True
                )
            ntp_all = per_pos.mean()
            ntp_l = per_pos[:, : W - 1].mean()
            ntp_g = per_pos[:, W - 1 :].mean()
            # Full-sequence NTP (with slight emphasis on long-range t>=128)
            loss = (0.5 * ntp_all + 0.5 * ntp_g) / grad_accum
            loss.backward()

            tot_loss += loss.item()
            tot_ntp_all += ntp_all.item() / grad_accum
            tot_ntp_g += ntp_g.item() / grad_accum
            tot_ntp_l += ntp_l.item() / grad_accum

        all_trainable = tpa_params + lora_params + extra_params
        gnorm = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).item())
        tpa_gnorm = float(
            torch.sqrt(sum(p.grad.float().pow(2).sum() for p in tpa_params if p.grad is not None) + 1e-12).item()
        )
        opt.step()

        rec = {
            "stage": "stage2_lora_tpa",
            "step": step + 1,
            "train_loss": float(tot_loss),
            "train_ntp_all": float(tot_ntp_all),
            "train_ntp_lt128": float(tot_ntp_l),
            "train_ntp_ge128": float(tot_ntp_g),
            "grad_norm": gnorm,
            "tpa_grad_norm": tpa_gnorm,
            "lr_tpa": float(opt.param_groups[0]["lr"]),
            "val_loss_all": float("nan"),
            "val_loss_ge128": float("nan"),
            "elapsed_s": round(time.time() - t0, 1),
        }

        if (step + 1) % eval_every == 0 or step == n_steps - 1:
            with torch.amp.autocast("cuda", dtype=base_dtype):
                ev = evaluate_lm_per_position(wrapper, val_seqs[:32], mode="tpa_recurrent", batch_size=2)
            rec["val_loss_all"] = ev["loss_all"]
            rec["val_loss_ge128"] = ev["loss_global_ge128"]
            if ev["loss_global_ge128"] < best_val_g:
                best_val_g = ev["loss_global_ge128"]
                if save_path is not None:
                    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                    state = {
                        "tpa_writer": wrapper.tpa_writer.state_dict(),
                        "lora_and_extra": {
                            k: v.detach().cpu()
                            for k, v in wrapper.base_model.named_parameters()
                            if v.requires_grad
                        },
                        "step": step + 1,
                        "val_loss_ge128": best_val_g,
                    }
                    torch.save(state, save_path)
            pbar.set_postfix(
                tr_g=f"{tot_ntp_g:.3f}",
                val_g=f"{ev['loss_global_ge128']:.4f}",
                gn=f"{gnorm:.2f}",
            )
        else:
            pbar.set_postfix(tr_g=f"{tot_ntp_g:.3f}", gn=f"{gnorm:.2f}")

        history.append(rec)
        if on_log is not None:
            on_log(rec)

    return {
        "history": history,
        "best_val_loss_ge128": best_val_g,
        "total_trainable_params": total_trainable,
        "elapsed_s": round(time.time() - t0, 1),
    }
