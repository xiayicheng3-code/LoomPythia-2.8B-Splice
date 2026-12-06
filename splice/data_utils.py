"""Data preparation and long-context passkey utilities for LoomPythia TPA preflight."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_ID = "Caiyun-AI/LoomPythia-2.8B"
HF_CACHE = "/home/user/.cache/huggingface"
DATA_DIR = Path("/home/user/preflight_data")


def get_tokenizer():
    os.environ["HF_HOME"] = HF_CACHE
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def build_or_load_long_doc_splits(
    seq_len: int = 1024,
    n_val: int = 64,
    n_calib: int = 16,
    n_train: int = 1024,
    dataset_name: str = "karpathy/climbmix-400b-shuffle",
    min_doc_tokens: int | None = None,
) -> Dict[str, torch.Tensor]:
    """Stream single coherent long documents (>= seq_len tokens) and save disjoint splits.

    Using single-document sequences guarantees that positions t >= 128 genuinely
    benefit from long-range context s <= t - 128 rather than crossing unrelated
    document boundaries.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_DIR / f"climbmix_long_T{seq_len}_v{n_val}_c{n_calib}_tr{n_train}.pt"
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    tok = get_tokenizer()
    min_tok = seq_len if min_doc_tokens is None else max(seq_len, min_doc_tokens)
    total_needed = n_val + n_calib + n_train

    ds = load_dataset(dataset_name, split="train", streaming=True)
    seqs: List[List[int]] = []
    docs_seen = 0
    for row in ds:
        docs_seen += 1
        text = row.get("text", "")
        if len(text) < min_tok * 3:  # fast char pre-filter (~3+ chars/tok)
            continue
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) >= min_tok:
            seqs.append(ids[:seq_len])
            if len(seqs) >= total_needed:
                break

    assert len(seqs) == total_needed, f"Only collected {len(seqs)}/{total_needed} long docs"
    all_t = torch.tensor(seqs, dtype=torch.long)
    splits = {
        "val": all_t[:n_val].contiguous(),
        "calib": all_t[n_val : n_val + n_calib].contiguous(),
        "train": all_t[n_val + n_calib :].contiguous(),
    }
    torch.save(splits, cache_path)
    print(f"Built disjoint single-doc splits from {docs_seen} streamed docs -> {cache_path}")
    return splits


def make_passkey_probe(
    tok,
    haystack_seqs: torch.Tensor,
    n_samples: int = 32,
    seq_len: int = 1024,
    needle_pos_tokens: int = 48,
    seed: int = 42,
) -> List[Tuple[torch.Tensor, str, int]]:
    """Build a T=1024 passkey retrieval probe where the needle lies in chunk 0 (s < 128)
    and the query is at the end (t ~ 980), strictly outside SWA-128's local window.

    Returns list of (prompt_ids [1, L], target_code_str, needle_token_pos).
    """
    gen = torch.Generator().manual_seed(seed)
    probes = []
    for i in range(n_samples):
        code = str(int(torch.randint(10000, 99999, (1,), generator=gen).item()))
        needle = f"\n\nImportant note: the secret passkey is {code}. Remember {code}.\n\n"
        query = "\n\nQuestion: What is the secret passkey mentioned earlier?\nAnswer: The secret passkey is"

        needle_ids = tok.encode(needle, add_special_tokens=False)
        query_ids = tok.encode(query, add_special_tokens=False)
        base = haystack_seqs[i % len(haystack_seqs)].tolist()

        prefix = base[:needle_pos_tokens]
        middle_len = seq_len - len(prefix) - len(needle_ids) - len(query_ids) - 8
        middle = base[needle_pos_tokens : needle_pos_tokens + middle_len]
        prompt = prefix + needle_ids + middle + query_ids
        probes.append((torch.tensor([prompt], dtype=torch.long), code, len(prefix)))
    return probes
