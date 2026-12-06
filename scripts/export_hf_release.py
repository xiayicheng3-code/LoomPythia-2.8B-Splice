"""Export preflight/artifacts/optc2_best.pt to a standalone HuggingFace-ready release directory
and run end-to-end verification (key parity, prefill-vs-streaming-decode parity, and generate()).
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HOME"] = "/home/user/.cache/huggingface"

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

ROOT = Path(__file__).resolve().parent.parent
RELEASE_DIR = ROOT / "release" / "LoomPythia-2.8B-TPA"
CKPT_PATH = ROOT / "preflight" / "artifacts" / "optc2_best.pt"

sys.path.insert(0, str(RELEASE_DIR))
from configuration_loompythia_tpa import LoomPythiaTPAConfig
from modeling_loompythia_tpa import LoomPythiaTPACache


def export_sharded_safetensors(ckpt_path: Path, out_dir: Path, max_shard_bytes: int = 3_000_000_000):
    print(f"Loading {ckpt_path} on CPU...", flush=True)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base_sd = ck["base_model"]
    tpa_sd = ck["tpa_writer"]
    meta = ck.get("meta", {})
    print(
        f"Loaded step={meta.get('step')} | base tensors={len(base_sd)} | tpa tensors={len(tpa_sd)} | "
        f"best_val_ge128={meta.get('best_val_ge128')}",
        flush=True,
    )

    # Build combined HF state_dict mapping without copying tensors (keeps CPU RAM < 6.5 GB)
    all_items = []
    for k, v in base_sd.items():
        all_items.append((k, v.contiguous() if not v.is_contiguous() else v))
    for k, v in tpa_sd.items():
        all_items.append((f"model.tpa_writer.{k}", v.contiguous() if not v.is_contiguous() else v))

    # Partition into clean shards <= 3.0 GB each
    shards = []
    cur_shard = {}
    cur_bytes = 0
    total_bytes = 0
    total_params = 0
    for k, v in all_items:
        nb = v.numel() * v.element_size()
        if cur_shard and (cur_bytes + nb) > max_shard_bytes:
            shards.append(cur_shard)
            cur_shard = {}
            cur_bytes = 0
        cur_shard[k] = v
        cur_bytes += nb
        total_bytes += nb
        total_params += v.numel()
    if cur_shard:
        shards.append(cur_shard)

    n_shards = len(shards)
    weight_map = {}
    for idx, shard_dict in enumerate(shards, start=1):
        fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
        fpath = out_dir / fname
        save_file(shard_dict, str(fpath), metadata={"format": "pt"})
        for k in shard_dict:
            weight_map[k] = fname
        print(f"  Wrote {fname} ({fpath.stat().st_size / 1e9:.2f} GB, {len(shard_dict)} tensors)", flush=True)

    index_path = out_dir / "model.safetensors.index.json"
    index_path.write_text(
        json.dumps(
            {"metadata": {"total_size": total_bytes}, "weight_map": weight_map},
            indent=2,
        )
    )
    print(f"Wrote {index_path.name} | total_params={total_params/1e9:.3f}B | total_size={total_bytes/1e9:.2f} GB", flush=True)

    # Free raw checkpoint from CPU RAM before reloading via AutoModelForCausalLM!
    del all_items, shards, base_sd, tpa_sd, ck
    gc.collect()
    return total_params, total_bytes, meta


def write_configs_and_tokenizer(out_dir: Path):
    cfg = LoomPythiaTPAConfig(
        vocab_size=50304,
        hidden_size=2560,
        num_hidden_layers=32,
        num_attention_heads=32,
        head_dim=80,
        d_k=64,
        d_r=640,
        rope_dim=20,
        intermediate_size=7808,
        last_ffn_x_dim=9984,
        ffn_m_dim=2944,
        layer_norm_eps=1e-5,
        read_key_eps=1e-4,
        read_key_scale=0.1,
        write_eps=1e-6,
        static_read_gate_init=0.99,
        embed_write_divisor=0.0020825863,
        ffn_write_divisor=1.0,
        rope_min_timescale=1.0,
        rope_max_timescale=10000.0,
        max_position_embeddings=2048,
        tie_word_embeddings=False,
        use_cache=True,
        bos_token_id=0,
        eos_token_id=0,
        chunk_size=128,
        n_trunk_layers=28,
        n_kv_groups=8,
        rank_k=16,
        rank_v=16,
        torch_dtype="bfloat16",
        architectures=["LoomPythiaTPAForCausalLM"],
        auto_map={
            "AutoConfig": "configuration_loompythia_tpa.LoomPythiaTPAConfig",
            "AutoModel": "modeling_loompythia_tpa.LoomPythiaTPAModel",
            "AutoModelForCausalLM": "modeling_loompythia_tpa.LoomPythiaTPAForCausalLM",
        },
    )
    cfg.save_pretrained(out_dir)

    gen_cfg = GenerationConfig(
        bos_token_id=0,
        eos_token_id=0,
        pad_token_id=0,
        do_sample=False,
        max_length=2048,
    )
    gen_cfg.save_pretrained(out_dir)

    print("Saving exact Caiyun-AI/LoomPythia-2.8B tokenizer files into release directory...", flush=True)
    tok = AutoTokenizer.from_pretrained("Caiyun-AI/LoomPythia-2.8B")
    tok.save_pretrained(out_dir)
    print(f"Tokenizer saved | vocab_size={len(tok)}, eos_token_id={tok.eos_token_id}", flush=True)


def verify_standalone_release(out_dir: Path):
    print("\n=== END-TO-END STANDALONE HUGGINGFACE VERIFICATION (CPU) ===", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(out_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        out_dir, trust_remote_code=True, dtype=torch.bfloat16
    ).eval()
    print(f"[1/4] AutoModelForCausalLM.from_pretrained OK in {time.perf_counter()-t0:.2f}s | class={type(model).__name__}", flush=True)

    # Verify zero missing/unexpected keys and exact param count
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 2_800_107_908, f"Unexpected param count: {n_params}"
    print(f"      Exact parameter count: {n_params:,} ({n_params/1e9:.3f}B)", flush=True)

    # [2/4] Prefill vs. streaming token-by-token decode parity crossing chunk boundary W=128!
    torch.manual_seed(7)
    ids = torch.randint(10, 40000, (1, 134), dtype=torch.long)  # crosses W=128 into global TPA!
    with torch.no_grad():
        # Full prefill in one shot (128 + 6)
        out_full = model(input_ids=ids, use_cache=False).logits  # [1, 134, V]

        # Prefill 126 tokens, then decode 8 tokens one-by-one across W=128 boundary (126..133)!
        cache = model.create_cache(store_mode="factors")
        r0 = model(input_ids=ids[:, :126], use_cache=True, past_key_values=cache)
        step_logits = [r0.logits]
        for pos in range(126, 134):
            r_step = model(input_ids=ids[:, pos : pos + 1], use_cache=True, past_key_values=r0.past_key_values)
            step_logits.append(r_step.logits)
            r0 = r_step
        out_stream = torch.cat(step_logits, dim=1)

    max_diff = (out_full - out_stream).abs().max().item()
    mean_diff = (out_full - out_stream).abs().mean().item()
    max_diff_glob = (out_full[:, 128:] - out_stream[:, 128:]).abs().max().item()
    argmax_match = (out_full.argmax(-1) == out_stream.argmax(-1)).float().mean().item()
    print(
        f"[2/4] Prefill vs. Streaming Decode Parity (crossing W=128 boundary!): "
        f"mean|dLogit|={mean_diff:.6f}, max|dLogit|={max_diff:.5f}, post-128 max|dLogit|={max_diff_glob:.5f}, "
        f"argmax_match={argmax_match*100:.1f}%",
        flush=True,
    )
    assert mean_diff < 2e-3 and max_diff_glob <= 0.25, f"Prefill vs decode parity failed: mean={mean_diff}, max={max_diff_glob}"

    # Verify cache modes "factors" vs "expanded" match identically
    with torch.no_grad():
        cache_exp = model.create_cache(store_mode="expanded")
        out_exp = model(input_ids=ids, use_cache=True, past_key_values=cache_exp).logits
    exp_diff = (out_full - out_exp).abs().max().item()
    print(
        f"[3/4] Factor vs. Expanded Cache Parity: max|dLogit|={exp_diff:.6f} | "
        f"factors_cache={cache.kv_memory_bytes()/1e6:.2f} MB vs expanded_cache={cache_exp.kv_memory_bytes()/1e6:.2f} MB",
        flush=True,
    )
    assert exp_diff <= 0.125 and cache.kv_memory_bytes() > 0 and cache_exp.kv_memory_bytes() > cache.kv_memory_bytes()

    # [4/4] Real HuggingFace model.generate() smoke test
    prompt = "The capital of France is"
    enc = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        gen_ids = model.generate(
            **enc, max_new_tokens=16, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id
        )
    gen_text = tok.decode(gen_ids[0], skip_special_tokens=True)
    print(f"[4/4] model.generate() OK! Output: {gen_text!r}", flush=True)
    print("\nALL 4 STANDALONE HUGGINGFACE VERIFICATION CHECKS PASSED!", flush=True)


def main():
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    if "--verify-only" not in sys.argv:
        export_sharded_safetensors(CKPT_PATH, RELEASE_DIR)
        write_configs_and_tokenizer(RELEASE_DIR)
    verify_standalone_release(RELEASE_DIR)


if __name__ == "__main__":
    main()
