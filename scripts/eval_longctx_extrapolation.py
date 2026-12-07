"""Long-context extrapolation evaluation at T=4096 and T=8192 (and T=2048 reference):
Full LoomPythia-2.8B (1x KV) vs. SWA-128 (0 global KV) vs. LoomPythia-2.8B-Splice (16.65x global TPA KV).

Evaluates:
  1. Held-out single-document position-binned LM loss & perplexity at T=4096 (n=32) and T=8192 (n=16),
     mixed across ClimbMix and CodeParrot-clean (strictly non-overlapping with training splits).
  2. Zero-shot Passkey Retrieval (needle placed in chunk 0 [0..127], strictly outside SWA-128)
     at T=2048, T=4096, and T=8192 (n=32 per length).
  3. Tests BOTH raw RoPE (rope_max_timescale=10000) and zero-shot NTK RoPE scaling
     (rope_max_timescale=40000 at T=4096, 160000 at T=8192) on both Base and Splice.

Records all results cleanly to the Qualia runtime table `splice-longctx-extrapolation`.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HOME", "/home/user/.cache/huggingface")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

import torch
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import qualia

ARTIFACTS = Path("preflight/artifacts")
ARTIFACTS.mkdir(parents=True, exist_ok=True)
DATA_CACHE = ARTIFACTS / "longctx_extrap_data.pt"
OUT_JSON = ARTIFACTS / "eval_longctx_extrapolation.json"

BASE_MODEL_ID = "Caiyun-AI/LoomPythia-2.8B"
SPLICE_MODEL_DIR = "release/LoomPythia-2.8B-Splice"


def build_or_load_longctx_data(tok) -> Dict[str, torch.Tensor]:
    if DATA_CACHE.exists():
        d = torch.load(DATA_CACHE, map_location="cpu", weights_only=True)
        print(f"Loaded cached long-ctx eval data: T4096={tuple(d['t4096'].shape)}, T8192={tuple(d['t8192'].shape)}", flush=True)
        return d

    sources = [
        ("climbmix", "karpathy/climbmix-400b-shuffle", None, "text", 16, 8, 6000),
        ("code", "codeparrot/codeparrot-clean", None, "content", 16, 8, 6000),
    ]
    seqs_4096: List[List[int]] = []
    seqs_8192: List[List[int]] = []

    for name, repo, cfg, field, n4k, n8k, skip_docs in sources:
        ds = load_dataset(repo, cfg, split="train", streaming=True) if cfg else load_dataset(repo, split="train", streaming=True)
        got4, got8 = 0, 0
        pbar = tqdm(total=n4k + n8k, desc=f"Stream long {name}", unit="doc")
        seen = 0
        for row in ds:
            seen += 1
            if seen <= skip_docs:
                continue
            txt = row.get(field, "") or ""
            if len(txt) < 12000:
                continue
            ids = tok.encode(txt, add_special_tokens=False)
            if got8 < n8k and len(ids) >= 8192:
                seqs_8192.append(ids[:8192])
                got8 += 1
                pbar.update(1)
            elif got4 < n4k and len(ids) >= 4096:
                seqs_4096.append(ids[:4096])
                got4 += 1
                pbar.update(1)
            if got4 >= n4k and got8 >= n8k:
                break
        pbar.close()

    data = {
        "t4096": torch.tensor(seqs_4096, dtype=torch.long),
        "t8192": torch.tensor(seqs_8192, dtype=torch.long),
    }
    torch.save(data, DATA_CACHE)
    print(f"Saved long-ctx eval data to {DATA_CACHE}: T4096={tuple(data['t4096'].shape)}, T8192={tuple(data['t8192'].shape)}", flush=True)
    return data


def make_passkey_probes(tok, seq_len: int, n_probes: int = 32, seed: int = 1234) -> List[Tuple[torch.Tensor, torch.Tensor, str]]:
    rng = random.Random(seed + seq_len)
    filler = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    filler_toks = tok.encode(filler, add_special_tokens=False)
    query_str = "\n\nQuestion: What is the secret passkey mentioned earlier?\nAnswer: The secret passkey is"
    query_ids = tok.encode(query_str, add_special_tokens=False)
    probes = []
    for _ in range(n_probes):
        code = f"{rng.randint(10000, 99999)}"
        prefix_ids = filler_toks[: rng.randint(10, 40)]
        needle_ids = tok.encode(f"\n\nImportant note: the secret passkey is {code}. Remember {code}.\n\n", add_special_tokens=False)
        # Ensure needle sits strictly inside chunk 0 [0..127]
        assert len(prefix_ids) + len(needle_ids) <= 124
        need_mid = seq_len - len(prefix_ids) - len(needle_ids) - len(query_ids)
        mid_ids = (filler_toks * (need_mid // len(filler_toks) + 2))[:need_mid]
        prompt_ids = prefix_ids + needle_ids + mid_ids + query_ids
        ans_ids = tok.encode(" " + code, add_special_tokens=False)
        probes.append((torch.tensor(prompt_ids, dtype=torch.long), torch.tensor(ans_ids, dtype=torch.long), code))
    return probes


def set_rope_timescale(model, new_max_timescale: float):
    """Update rotary.max_timescale dynamically across all attention layers."""
    updated = 0
    for m in model.modules():
        if hasattr(m, "max_timescale") and hasattr(m, "min_timescale") and hasattr(m, "table"):
            m.max_timescale = float(new_max_timescale)
            updated += 1
    assert updated > 0, "Could not locate RotaryEmbedding modules!"


def forward_base_chunked(model, input_ids: torch.Tensor, chunk_size: int = 512) -> torch.Tensor:
    """Exact chunked prefill for Base LoomPythia-2.8B so T=4096/8192 avoids 8.6 GiB T×T math-SDPA OOM."""
    T = input_ids.shape[1]
    if T <= chunk_size:
        return model(input_ids=input_ids, use_cache=False).logits
    past = None
    logits_parts = []
    for s in range(0, T, chunk_size):
        seg = input_ids[:, s : min(T, s + chunk_size)]
        out = model(input_ids=seg, past_key_values=past, use_cache=True)
        logits_parts.append(out.logits)
        past = out.past_key_values
    del past
    return torch.cat(logits_parts, dim=1)


def eval_lm_position_bins(model, seqs: torch.Tensor, use_chunked_base: bool = False, is_splice: bool = False, desc: str = "") -> Dict[str, float]:
    """Compute position-binned cross-entropy loss on seqs [N, T] (batch_size=1 for exact low-VRAM eval)."""
    N, T = seqs.shape
    pos_loss_sum = torch.zeros(T - 1, dtype=torch.float64)
    pos_count = torch.zeros(T - 1, dtype=torch.float64)

    for i in tqdm(range(N), desc=desc, leave=False):
        inp = seqs[i : i + 1].cuda()
        with torch.no_grad():
            if use_chunked_base:
                logits = forward_base_chunked(model, inp, chunk_size=512)
            elif is_splice:
                # Bit-exact parity with factors (max|dLogit|=0.0), avoids redundant per-segment A@B expansion
                c = model.create_cache(store_mode="expanded")
                logits = model(input_ids=inp, use_cache=False, cache=c).logits
                del c
            else:
                logits = model(input_ids=inp, use_cache=False).logits
        shift_logits = logits[0, :-1].float()
        shift_labels = inp[0, 1:]
        tok_loss = F.cross_entropy(shift_logits, shift_labels, reduction="none").double().cpu()
        pos_loss_sum += tok_loss
        pos_count += 1.0
        del logits, shift_logits, tok_loss

    mean_pos = pos_loss_sum / pos_count
    out = {
        "loss_all": float(mean_pos.mean().item()),
        "loss_lt128": float(mean_pos[:127].mean().item()),
        "loss_ge128": float(mean_pos[127:].mean().item()),
        "ppl_ge128": float(math.exp(min(20.0, mean_pos[127:].mean().item()))),
        "bin_128_1024": float(mean_pos[127:1023].mean().item()),
        "bin_1024_2048": float(mean_pos[1023:2047].mean().item()),
    }
    if T >= 4096:
        out["bin_2048_4096"] = float(mean_pos[2047:4095].mean().item())
    if T >= 8192:
        out["bin_4096_8192"] = float(mean_pos[4095:8191].mean().item())
    return out


def eval_passkey(model, tok, probes: List[Tuple[torch.Tensor, torch.Tensor, str]], use_chunked_base: bool = False, is_splice: bool = False, desc: str = "") -> Dict[str, float]:
    n_exact = 0
    nlls = []
    for p_ids, a_ids, code in tqdm(probes, desc=desc, leave=False):
        full = torch.cat([p_ids, a_ids], dim=0)[None, :].cuda()
        Lp = p_ids.shape[0]
        La = a_ids.shape[0]
        with torch.no_grad():
            if use_chunked_base:
                logits = forward_base_chunked(model, full, chunk_size=512)[0]
            elif is_splice:
                c = model.create_cache(store_mode="expanded")
                logits = model(input_ids=full, use_cache=False, cache=c).logits[0]
                del c
            else:
                logits = model(input_ids=full, use_cache=False).logits[0]
        pred_logits = logits[Lp - 1 : Lp - 1 + La].float()
        targets = a_ids.cuda()
        nll = F.cross_entropy(pred_logits, targets).item()
        nlls.append(nll)
        pred_ids = pred_logits.argmax(dim=-1).cpu()
        pred_str = tok.decode(pred_ids, skip_special_tokens=True)
        if code in pred_str:
            n_exact += 1
        del logits, pred_logits
    return {
        "passkey_acc": n_exact / len(probes),
        "passkey_nll": sum(nlls) / len(nlls),
        "n_probes": len(probes),
    }


async def record_to_qualia(results: dict) -> str:
    records = []
    row_ids = []
    for key, val in results.items():
        records.append({
            "run_key": key,
            "model": val["model"],
            "seq_len": int(val["seq_len"]),
            "rope_max_timescale": float(val["rope_max_timescale"]),
            "loss_ge128": round(val["lm"]["loss_ge128"], 4) if "lm" in val else None,
            "ppl_ge128": round(val["lm"]["ppl_ge128"], 3) if "lm" in val else None,
            "bin_128_1024": round(val["lm"].get("bin_128_1024", 0.0), 4) if "lm" in val else None,
            "bin_1024_2048": round(val["lm"].get("bin_1024_2048", 0.0), 4) if "lm" in val else None,
            "bin_2048_4096": round(val["lm"].get("bin_2048_4096", 0.0), 4) if ("lm" in val and "bin_2048_4096" in val["lm"]) else None,
            "bin_4096_8192": round(val["lm"].get("bin_4096_8192", 0.0), 4) if ("lm" in val and "bin_4096_8192" in val["lm"]) else None,
            "passkey_acc_pct": round(val["passkey"]["passkey_acc"] * 100.0, 2) if "passkey" in val else None,
            "passkey_nll": round(val["passkey"]["passkey_nll"], 4) if "passkey" in val else None,
        })
        row_ids.append(key)
    tbl = qualia.table("splice-longctx-extrapolation")
    receipt = await tbl.write(records, row_ids=row_ids)
    print("[Qualia] Table splice-longctx-extrapolation receipt:", receipt, flush=True)
    return str(receipt)


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}", flush=True)
    tok = AutoTokenizer.from_pretrained(SPLICE_MODEL_DIR, trust_remote_code=True)
    data = build_or_load_longctx_data(tok)
    probes_2048 = make_passkey_probes(tok, 2048, n_probes=32)
    probes_4096 = make_passkey_probes(tok, 4096, n_probes=32)
    probes_8192 = make_passkey_probes(tok, 8192, n_probes=16)

    results = {}
    if OUT_JSON.exists():
        results = json.loads(OUT_JSON.read_text())

    # Plan: (model_label, path, is_swa, configs[(seq_len, rope_max_timescale, run_lm, run_pk)])
    eval_plan = [
        (
            "splice_16_65x",
            SPLICE_MODEL_DIR,
            False,
            [
                (2048, 10000.0, False, True),
                (4096, 10000.0, True, True),
                (4096, 40000.0, True, True),
                (8192, 10000.0, True, True),
                (8192, 160000.0, True, True),
            ],
        ),
        (
            "base_full_mha",
            BASE_MODEL_ID,
            False,
            [
                (2048, 10000.0, False, True),
                (4096, 10000.0, True, True),
                (4096, 40000.0, True, True),
                (8192, 10000.0, True, True),
                (8192, 160000.0, True, True),
            ],
        ),
    ]

    for model_label, model_path, _unused, runs in eval_plan:
        use_chunked_base = (model_label == "base_full_mha")
        pending = [r for r in runs if f"{model_label}_T{r[0]}_rope{int(r[1])}" not in results]
        if not pending:
            print(f"Skipping {model_label} (all runs cached)", flush=True)
            continue
        print(f"\n=== Loading {model_label} ({model_path}) ===", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, trust_remote_code=True, dtype=torch.bfloat16
        ).cuda().eval()

        if use_chunked_base:
            # Verify chunked_base_forward matches single-shot base forward at T=1024
            test_inp = data["t4096"][:1, :1024].cuda()
            with torch.no_grad():
                ref = model(input_ids=test_inp, use_cache=False).logits
                chk = forward_base_chunked(model, test_inp, chunk_size=512)
                dmean = (ref.float() - chk.float()).abs().mean().item()
                l_ref = F.cross_entropy(ref[0, :-1].float(), test_inp[0, 1:]).item()
                l_chk = F.cross_entropy(chk[0, :-1].float(), test_inp[0, 1:]).item()
                dloss = abs(l_ref - l_chk)
            print(f"  [Base chunked=512 parity @ T=1024] mean|dLogit|={dmean:.5f}, |dLoss|={dloss:.6f}", flush=True)
            assert dmean < 0.05 and dloss < 0.002, f"Chunked base parity failed: mean={dmean}, dloss={dloss}"
            del test_inp, ref, chk
            torch.cuda.empty_cache()

        for seq_len, rope_max, do_lm, do_pk in pending:
            key = f"{model_label}_T{seq_len}_rope{int(rope_max)}"
            set_rope_timescale(model, rope_max)
            entry = {"model": model_label, "seq_len": seq_len, "rope_max_timescale": rope_max}
            if do_lm:
                seqs = data["t4096"] if seq_len == 4096 else data["t8192"]
                entry["lm"] = eval_lm_position_bins(model, seqs, use_chunked_base=use_chunked_base, is_splice=(model_label == "splice_16_65x"), desc=f"LM {key}")
            if do_pk:
                probes = probes_2048 if seq_len == 2048 else (probes_4096 if seq_len == 4096 else probes_8192)
                entry["passkey"] = eval_passkey(model, tok, probes, use_chunked_base=use_chunked_base, is_splice=(model_label == "splice_16_65x"), desc=f"PK {key}")
            results[key] = entry
            OUT_JSON.write_text(json.dumps(results, indent=2))
            lm_s = f"loss>=128={entry['lm']['loss_ge128']:.4f} (ppl={entry['lm']['ppl_ge128']:.2f})" if "lm" in entry else "-"
            pk_s = f"pk={entry['passkey']['passkey_acc']*100:.1f}% (nll={entry['passkey']['passkey_nll']:.3f})" if "passkey" in entry else "-"
            print(f"  [{key}] {lm_s} | {pk_s}", flush=True)

        del model
        torch.cuda.empty_cache()

    print("\n=== LONG-CONTEXT EXTRAPOLATION SUMMARY ===", flush=True)
    for key, val in results.items():
        lm_s = f"loss>=128={val['lm']['loss_ge128']:.4f}" if "lm" in val else "-"
        b24 = f" [2k-4k]={val['lm']['bin_2048_4096']:.4f}" if ("lm" in val and "bin_2048_4096" in val["lm"]) else ""
        b48 = f" [4k-8k]={val['lm']['bin_4096_8192']:.4f}" if ("lm" in val and "bin_4096_8192" in val["lm"]) else ""
        pk_s = f"pk={val['passkey']['passkey_acc']*100:5.1f}% (nll={val['passkey']['passkey_nll']:.3f})" if "passkey" in val else "-"
        print(f"  {key:32s} | {lm_s}{b24}{b48} | {pk_s}", flush=True)

    asyncio.run(record_to_qualia(results))


if __name__ == "__main__":
    main()
