"""Fast parallel 4-domain T=2048 dataset builder for Option C-2 (30M unique tokens).

Protocol:
  - Held-out val (40 seqs per domain = 160 seqs, 328K tok): 100% strictly single-document T=2048
    across all 4 domains (ClimbMix, FineMath-3+, CodeParrot-clean, Cosmopedia-v2).
  - Train (30.0M unique tokens):
      * ClimbMix (4,960 seqs) & CodeParrot (3,260 seqs): 100% single-document T=2048.
      * FineMath-3+ (3,500 seqs) & Cosmopedia-v2 (3,260 seqs): long-doc (>=768 tok) EOS-packed
        T=2048 sequences so rich 800-1800 tok textbooks/proofs are included cleanly without
        40-minute streaming stalls or boilerplate length bias.
"""

from __future__ import annotations

import concurrent.futures
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["HF_HOME"] = "/home/user/.cache/huggingface"
os.environ["TOKENIZERS_PARALLELISM"] = "true"

import torch
from datasets import load_dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from splice.data_utils import DATA_DIR, build_or_load_long_doc_splits, get_tokenizer, make_passkey_probe

ARTIFACTS = Path("preflight/artifacts")
ARTIFACTS.mkdir(parents=True, exist_ok=True)

# (name, hf_repo, hf_cfg, text_field, n_val_single_doc, n_train, pack_train_min_tok)
DOMAIN_TARGETS = [
    ("climbmix",   "karpathy/climbmix-400b-shuffle", None,             "text",    40, 4960, 0),
    ("finemath",   "HuggingFaceTB/finemath",         "finemath-3plus", "text",    40, 3500, 768),
    ("code",       "codeparrot/codeparrot-clean",    None,             "content", 40, 3260, 0),
    ("cosmopedia", "HuggingFaceTB/smollm-corpus",    "cosmopedia-v2",  "text",    40, 3260, 768),
]


def _stream_one_domain(
    name: str,
    repo: str,
    cfg: str | None,
    field: str,
    n_val: int,
    n_train: int,
    pack_min_tok: int,
    seq_len: int = 2048,
) -> Tuple[str, torch.Tensor, torch.Tensor]:
    t0 = time.time()
    dom_cache = DATA_DIR / f"optc2_dom_{name}_T{seq_len}.pt"
    if dom_cache.exists():
        d = torch.load(dom_cache, map_location="cpu", weights_only=True)
        print(f"[{name}] Loaded cached domain split: val={tuple(d['val'].shape)}, train={tuple(d['train'].shape)}", flush=True)
        return name, d["val"], d["train"]

    tok = get_tokenizer()
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    ds = load_dataset(repo, cfg, split="train", streaming=True) if cfg else load_dataset(repo, split="train", streaming=True)

    val_seqs: List[List[int]] = []
    train_seqs: List[List[int]] = []
    pack_buf: List[int] = []

    min_chars = int((pack_min_tok if pack_min_tok > 0 else seq_len) * 2.5)
    seen = 0
    txt_buf: List[str] = []
    pbar = tqdm(total=n_val + n_train, desc=f"Stream {name}", unit="seq", leave=True)

    def _flush(texts: List[str]):
        nonlocal pack_buf
        enc = tok(texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        for ids in enc:
            n_tok = len(ids)
            # First fill strictly single-document T=2048 val set
            if len(val_seqs) < n_val and n_tok >= seq_len:
                val_seqs.append(ids[:seq_len])
                pbar.update(1)
                continue
            if len(train_seqs) >= n_train:
                continue
            if pack_min_tok == 0:
                if n_tok >= seq_len:
                    train_seqs.append(ids[:seq_len])
                    pbar.update(1)
                    if n_tok >= 2 * seq_len and len(train_seqs) < n_train:
                        train_seqs.append(ids[seq_len : 2 * seq_len])
                        pbar.update(1)
            else:
                if n_tok >= seq_len:
                    train_seqs.append(ids[:seq_len])
                    pbar.update(1)
                elif n_tok >= pack_min_tok:
                    if pack_buf:
                        pack_buf.append(eos_id)
                    pack_buf.extend(ids)
                    while len(pack_buf) >= seq_len and len(train_seqs) < n_train:
                        train_seqs.append(pack_buf[:seq_len])
                        pack_buf = pack_buf[seq_len:]
                        pbar.update(1)

    for row in ds:
        seen += 1
        txt = row.get(field, "") or ""
        if len(txt) < min_chars:
            continue
        txt_buf.append(txt)
        if len(txt_buf) >= 256:
            _flush(txt_buf)
            txt_buf.clear()
            if len(val_seqs) >= n_val and len(train_seqs) >= n_train:
                break
    if txt_buf and (len(val_seqs) < n_val or len(train_seqs) < n_train):
        _flush(txt_buf)
    pbar.close()

    assert len(val_seqs) >= n_val and len(train_seqs) >= n_train, (
        f"{name}: got val={len(val_seqs)}/{n_val}, train={len(train_seqs)}/{n_train}"
    )
    val_t = torch.tensor(val_seqs[:n_val], dtype=torch.long)
    tr_t = torch.tensor(train_seqs[:n_train], dtype=torch.long)
    torch.save({"val": val_t, "train": tr_t}, dom_cache)
    print(f"[{name}] Done in {time.time()-t0:.1f}s | seen={seen:,} docs | val={tuple(val_t.shape)}, train={tuple(tr_t.shape)}", flush=True)
    return name, val_t, tr_t


def build_or_load_optc2_dataset(seq_len: int = 2048) -> Dict[str, object]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_DIR / f"optc2_4domains_T{seq_len}.pt"
    val_persist = ARTIFACTS / f"optc2_val_4domains_T{seq_len}.pt"
    if cache_path.exists():
        print(f"Loaded cached Option C-2 dataset from {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    val_dict: Dict[str, torch.Tensor] = {}
    train_dict: Dict[str, torch.Tensor] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(_stream_one_domain, name, repo, cfg, field, nv, ntr, pmin, seq_len)
            for name, repo, cfg, field, nv, ntr, pmin in DOMAIN_TARGETS
        ]
        for f in concurrent.futures.as_completed(futs):
            name, vt, trt = f.result()
            val_dict[name] = vt
            train_dict[name] = trt

    cm_1024 = build_or_load_long_doc_splits(seq_len=1024, n_val=64, n_calib=16, n_train=64)
    tok = get_tokenizer()
    probes_2048 = make_passkey_probe(tok, val_dict["climbmix"], n_samples=32, seq_len=2048, seed=2048)
    probes_1024 = make_passkey_probe(tok, cm_1024["val"], n_samples=32, seq_len=1024, seed=1234)

    payload = {
        "val_2048": val_dict,
        "train_2048": train_dict,
        "val_1024_climbmix": cm_1024["val"],
        "probes_2048": probes_2048,
        "probes_1024": probes_1024,
    }
    torch.save(payload, cache_path)
    torch.save(
        {
            "val_2048": val_dict,
            "val_1024_climbmix": cm_1024["val"],
            "probes_2048": probes_2048,
            "probes_1024": probes_1024,
        },
        val_persist,
    )
    tot_train_toks = sum(v.numel() for v in train_dict.values())
    print(
        f"\nBuilt Option C-2 4-domain T={seq_len} dataset in {time.time()-t0:.1f}s | "
        f"total unique train tokens={tot_train_toks/1e6:.2f}M -> {cache_path}",
        flush=True,
    )
    return payload


if __name__ == "__main__":
    build_or_load_optc2_dataset(seq_len=2048)
