"""Evaluation utilities: position-binned perplexity and long-context passkey retrieval."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from splice.loom_tpa_surgery import BlockRecurrentTPALoomPythia


@torch.no_grad()
def evaluate_lm_per_position(
    wrapper: BlockRecurrentTPALoomPythia,
    val_seqs: torch.Tensor,
    mode: str = "tpa_recurrent",
    batch_size: int = 2,
) -> Dict[str, object]:
    """Evaluate NTP loss overall, on local prefix (t < 128), on long-range (t >= 128),
    and per 128-token chunk bin.

    Supported modes:
      - "full": vanilla full-attention LoomPythiaForCausalLM
      - "swa": Chunk-128 SWA-only (zero global KV)
      - "oracle_gqa": Chunk-128 SWA + group-averaged pretrained global KV over current 8x4 head groups
      - "tpa_recurrent": Chunk-128 Block-Recurrent Unified TPA-KV
    """
    wrapper.eval()
    device = next(wrapper.base_model.parameters()).device
    W = wrapper.chunk_size
    T = val_seqs.shape[1]
    loss_sum = torch.zeros(T - 1, dtype=torch.float64)
    n_seqs = 0

    for start in range(0, len(val_seqs), batch_size):
        batch = val_seqs[start : start + batch_size].to(device)
        B = batch.shape[0]
        if mode == "full":
            out = wrapper.base_model(input_ids=batch, use_cache=False)
            logits = out.logits  # FP32 [B, T, V]
            per_pos = F.cross_entropy(
                logits[:, :-1, :].transpose(1, 2), batch[:, 1:], reduction="none"
            )
        elif mode == "oracle_gqa":
            _, _, k_all, v_all, _ = wrapper.extract_teacher_kv_and_trunk(batch)
            L, n = k_all.shape[1], k_all.shape[2]
            H_kv = wrapper.n_kv_groups
            g_sz = n // H_kv
            k_glob = k_all.view(B, L, H_kv, g_sz, T, -1).mean(dim=3)
            v_glob = v_all.view(B, L, H_kv, g_sz, T, -1).mean(dim=3)
            _, per_pos = wrapper.forward_logits_and_loss(
                batch, mode="oracle_gqa", oracle_k_glob=k_glob, oracle_v_glob=v_glob, return_per_pos=True
            )
        else:
            _, per_pos = wrapper.forward_logits_and_loss(batch, mode=mode, return_per_pos=True)

        loss_sum += per_pos.double().sum(dim=0).cpu()
        n_seqs += B

    per_pos_mean = (loss_sum / n_seqs).numpy()  # length T - 1, index i predicts token i+1
    # Positions i = 0..W-2 predict tokens 1..W-1 (strictly local, t < W)
    # Positions i >= W-1 predict tokens W..T-1 (global TPA active, t >= W)
    loss_all = float(per_pos_mean.mean())
    loss_local = float(per_pos_mean[: W - 1].mean())
    loss_global = float(per_pos_mean[W - 1 :].mean())

    n_chunks = T // W
    chunk_losses = []
    for c in range(n_chunks):
        s_i = c * W
        e_i = min((c + 1) * W, T - 1)
        chunk_losses.append(float(per_pos_mean[s_i:e_i].mean()))

    return {
        "loss_all": loss_all,
        "ppl_all": float(math.exp(loss_all)),
        "loss_local_lt128": loss_local,
        "ppl_local_lt128": float(math.exp(loss_local)),
        "loss_global_ge128": loss_global,
        "ppl_global_ge128": float(math.exp(loss_global)),
        "chunk_losses": chunk_losses,
        "per_pos_loss": per_pos_mean.tolist(),
    }


@torch.no_grad()
def evaluate_passkey_probe(
    wrapper: BlockRecurrentTPALoomPythia,
    tok,
    probes: List[Tuple[torch.Tensor, str, int]],
    mode: str = "tpa_recurrent",
    max_new_tokens: int = 8,
) -> Dict[str, object]:
    """Greedy-decode passkey completion for T~1024 prompts where the needle sits in chunk 0.

    Also measures mean NLL on the target passkey digit tokens (continuous retrieval signal
    even before 100% exact-match emergence!).
    """
    wrapper.eval()
    device = next(wrapper.base_model.parameters()).device
    W = wrapper.chunk_size

    exact_hits = 0
    digit_nlls = []
    examples = []

    for idx, (prompt_ids, code, _) in enumerate(probes):
        code_ids = tok.encode(" " + code, add_special_tokens=False)
        # Pad full sequence [prompt + code] to multiple of W for chunked modes
        full_ids = prompt_ids[0].tolist() + code_ids
        pad_len = (W - (len(full_ids) % W)) % W
        padded = full_ids + [tok.eos_token_id] * pad_len
        inp = torch.tensor([padded], dtype=torch.long, device=device)

        if mode == "full":
            logits = wrapper.base_model(input_ids=inp, use_cache=False).logits
        else:
            logits, _ = wrapper.forward_logits_and_loss(inp, mode=mode, return_per_pos=False)

        # NLL of the target passkey tokens given exact prompt
        p_len = prompt_ids.shape[1]
        pred_logits = logits[0, p_len - 1 : p_len - 1 + len(code_ids)]
        target_t = torch.tensor(code_ids, dtype=torch.long, device=device)
        nll = F.cross_entropy(pred_logits, target_t).item()
        digit_nlls.append(nll)

        # Greedy next-token check via teacher-forced argmax + short autoregressive rollout
        gen_ids = prompt_ids[0].tolist()
        for _ in range(max_new_tokens):
            pl = (W - (len(gen_ids) % W)) % W
            arr = torch.tensor([gen_ids + [tok.eos_token_id] * pl], dtype=torch.long, device=device)
            if mode == "full":
                lg = wrapper.base_model(input_ids=arr, use_cache=False).logits
            else:
                lg, _ = wrapper.forward_logits_and_loss(arr, mode=mode, return_per_pos=False)
            nxt = int(lg[0, len(gen_ids) - 1].argmax().item())
            gen_ids.append(nxt)
        decoded = tok.decode(gen_ids[p_len:], skip_special_tokens=True)
        hit = code in decoded
        exact_hits += int(hit)
        if idx < 4:
            examples.append({"target": code, "pred": decoded.strip(), "hit": hit, "nll": round(nll, 3)})

    return {
        "passkey_exact_acc": float(exact_hits / len(probes)),
        "passkey_hits": int(exact_hits),
        "passkey_total": int(len(probes)),
        "passkey_mean_nll": float(np.mean(digit_nlls)),
        "examples": examples,
    }
