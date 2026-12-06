"""Standalone CLI inference & passkey retrieval demo for LoomPythia-2.8B-Splice.

Examples:
  # Standard generation (GPU bf16 or CPU)
  python release/LoomPythia-2.8B-Splice/infer.py \
      --model-dir release/LoomPythia-2.8B-Splice \
      --prompt "The shared semantic matrix memory in LoomFormer allows" \
      --max-new-tokens 64

  # Long-context passkey retrieval demo (needle >128 tokens before query)
  python release/LoomPythia-2.8B-Splice/infer.py \
      --model-dir release/LoomPythia-2.8B-Splice \
      --passkey-demo --passkey-len 512 --cache-mode factors
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer


def build_passkey_prompt(tok, target_len: int = 512, code: str = "48291") -> str:
    filler = (
        "The grass is green. The sky is blue. The sun is yellow. "
        "Here we go. There and back again. "
    )
    needle = f"\n\nImportant note: the secret passkey is {code}. Remember {code}.\n\n"
    query = "\n\nQuestion: What is the secret passkey mentioned earlier?\nAnswer: The secret passkey is"
    prefix = filler * 2
    n_rep = max(4, (target_len - 96) // max(1, len(tok.encode(filler, add_special_tokens=False))))
    return prefix + needle + (filler * n_rep) + query


def main():
    parser = argparse.ArgumentParser(description="Run inference with standalone LoomPythia-2.8B-Splice")
    parser.add_argument("--model-dir", type=str, default=str(Path(__file__).resolve().parent))
    parser.add_argument("--prompt", type=str, default="In a distant galaxy, astronomers discovered a signal that")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0, help="0.0 = greedy decoding")
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--cache-mode", type=str, default="factors", choices=["factors", "partial", "expanded"])
    parser.add_argument(
        "--expanded-layers",
        type=int,
        default=16,
        help="Number of layers (0..32) pre-expanded into 4:1 GQA when --cache-mode=partial",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--passkey-demo", action="store_true")
    parser.add_argument("--passkey-len", type=int, default=512)
    args = parser.parse_args()

    model_dir = Path(args.model_dir).resolve()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32

    print(f"Loading LoomPythia-2.8B-Splice from {model_dir} on {device} ({dtype})...")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, trust_remote_code=True, dtype=dtype
    ).to(device).eval()
    print(f"Loaded in {time.perf_counter() - t0:.2f}s | params={sum(p.numel() for p in model.parameters())/1e9:.3f}B")

    prompt = build_passkey_prompt(tok, target_len=args.passkey_len) if args.passkey_demo else args.prompt
    enc = tok(prompt, return_tensors="pt").to(device)
    prompt_len = enc["input_ids"].shape[1]

    cache = model.create_cache(store_mode=args.cache_mode, expanded_layers=args.expanded_layers)

    gen_kwargs = {
        "max_new_tokens": 12 if args.passkey_demo else args.max_new_tokens,
        "do_sample": args.temperature > 0.0,
        "pad_token_id": tok.eos_token_id,
        "use_cache": True,
        "cache": cache,
    }
    if args.temperature > 0.0:
        gen_kwargs["temperature"] = args.temperature
        gen_kwargs["top_p"] = args.top_p
    if args.stream:
        gen_kwargs["streamer"] = TextStreamer(tok, skip_prompt=True)

    t_gen = time.perf_counter()
    with torch.no_grad():
        out_ids = model.generate(**enc, **gen_kwargs)
    dt = time.perf_counter() - t_gen
    gen_tokens = out_ids.shape[1] - prompt_len
    completion = tok.decode(out_ids[0, prompt_len:], skip_special_tokens=True)

    # Report exact KV cache compression vs. Full 32-layer 32-head MHA
    tot_len = out_ids.shape[1]
    bytes_per_elem = 2 if dtype == torch.bfloat16 else 4
    full_mha_bytes = tot_len * model.config.num_hidden_layers * model.config.num_attention_heads * (
        model.config.qk_dim + model.config.head_dim
    ) * bytes_per_elem
    actual_bytes = cache.kv_memory_bytes()
    global_bytes = cache.global_kv_memory_bytes()
    k_exp = cache.expanded_layers
    k_fac = model.config.num_hidden_layers - k_exp
    global_floats_per_tok = k_exp * model.config.n_kv_groups * (model.config.qk_dim + model.config.head_dim)
    if k_fac > 0:
        global_floats_per_tok += (
            model.config.rank_k * (k_fac * model.config.n_kv_groups + model.config.qk_dim)
            + model.config.rank_v * (k_fac * model.config.n_kv_groups + model.config.head_dim)
        )
    full_floats_per_tok = (
        model.config.num_hidden_layers * model.config.num_attention_heads * (model.config.qk_dim + model.config.head_dim)
    )

    if not args.stream:
        print("\n=== PROMPT ===" if not args.passkey_demo else f"\n=== PASSKEY DEMO (prompt={prompt_len} tok, expected=48291) ===")
        print(prompt if not args.passkey_demo else f"[...{prompt_len} tokens with secret passkey 48291 in chunk 0...]")
        print("\n=== COMPLETION ===")
        print(completion)

    print(
        f"\n[Stats] prompt={prompt_len} tok | generated={gen_tokens} tok in {dt:.2f}s ({gen_tokens/max(dt,1e-6):.2f} tok/s) | "
        f"cache_mode={args.cache_mode} (expanded_layers={k_exp}/{model.config.num_hidden_layers}) | "
        f"active_cache={actual_bytes/1e6:.2f} MB (global={global_bytes/1e6:.2f} MB) vs full_MHA={full_mha_bytes/1e6:.2f} MB | "
        f"asymptotic global KV compression={full_floats_per_tok/global_floats_per_tok:.2f}x"
    )


if __name__ == "__main__":
    main()
