"""Hugging Face ZeroGPU Gradio Demo for LoomPythia-2.8B-Splice.

ZeroGPU-safe: loads tokenizer and BF16 model weights on CPU at import time and moves
to CUDA only inside `@spaces.GPU` decorated functions. Falls back cleanly on local CPU/GPU.
"""

from __future__ import annotations

import os
import time

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import spaces

    gpu_decorator = spaces.GPU(duration=60)
except ImportError:
    def gpu_decorator(fn):
        return fn

MODEL_ID = os.environ.get("SPLICE_MODEL_ID", "YichengXia/LoomPythia-2.8B-Splice")

# Load on CPU at startup (required for HF ZeroGPU: never initialize CUDA in main process)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    dtype=torch.bfloat16,
).eval()

CACHE_MODE_MAP = {
    "factors (16.65x KV, Triton SRAM)": ("factors", 0),
    "partial (6.14x KV, 16/32 GQA layers)": ("partial", 16),
    "expanded (4.00x KV, 32/32 GQA layers)": ("expanded", 32),
}


def build_passkey_prompt(target_len: int, code: str) -> str:
    filler = (
        "The grass is green. The sky is blue. The sun is yellow. "
        "Here we go. There and back again. "
    )
    needle = f"\n\nImportant note: the secret passkey is {code}. Remember {code}.\n\n"
    query = "\n\nQuestion: What is the secret passkey mentioned earlier?\nAnswer: The secret passkey is"
    prefix = filler * 2
    filler_toks = max(1, len(tokenizer.encode(filler, add_special_tokens=False)))
    n_rep = max(4, (int(target_len) - 96) // filler_toks)
    return prefix + needle + (filler * n_rep) + query


def format_kv_stats(cache, prompt_len: int, gen_len: int, elapsed_s: float) -> str:
    tot_len = prompt_len + gen_len
    cfg = model.config
    full_mha_mb = (
        tot_len * cfg.num_hidden_layers * cfg.num_attention_heads * (cfg.qk_dim + cfg.head_dim) * 2
    ) / 1e6
    global_mb = cache.global_kv_memory_bytes() / 1e6
    total_mb = cache.kv_memory_bytes() / 1e6

    k_exp = cache.expanded_layers
    k_fac = cfg.num_hidden_layers - k_exp
    glob_floats = k_exp * cfg.n_kv_groups * (cfg.qk_dim + cfg.head_dim)
    if k_fac > 0:
        glob_floats += cfg.rank_k * (k_fac * cfg.n_kv_groups + cfg.qk_dim) + cfg.rank_v * (
            k_fac * cfg.n_kv_groups + cfg.head_dim
        )
    full_floats = cfg.num_hidden_layers * cfg.num_attention_heads * (cfg.qk_dim + cfg.head_dim)
    asymp_ratio = full_floats / glob_floats

    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    tok_s = gen_len / max(elapsed_s, 1e-6)
    return (
        f"**Device:** `{device_name}` · **Latency:** `{elapsed_s:.2f}s` (`{tok_s:.1f} tok/s`)\n\n"
        f"**Tokens:** `{prompt_len}` prompt + `{gen_len}` generated = `{tot_len}` total\n\n"
        f"**Global KV Cache:** `{global_mb:.2f} MB` (`{total_mb:.2f} MB` incl. O(1) 127-tok local window) "
        f"vs. **`{full_mha_mb:.2f} MB`** Full 32H MHA — **`{asymp_ratio:.2f}x`** asymptotic global KV compression"
    )


def _run_generate(prompt: str, max_new_tokens: int, temperature: float, cache_label: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    store_mode, expanded_layers = CACHE_MODE_MAP[cache_label]
    cache = model.create_cache(store_mode=store_mode, expanded_layers=expanded_layers)

    enc = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = int(enc["input_ids"].shape[1])

    gen_kwargs = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": float(temperature) > 0.0,
        "pad_token_id": tokenizer.eos_token_id,
        "use_cache": True,
        "cache": cache,
    }
    if float(temperature) > 0.0:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = 0.95

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out_ids = model.generate(**enc, **gen_kwargs)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    gen_ids = out_ids[0, prompt_len:]
    completion = tokenizer.decode(gen_ids, skip_special_tokens=True)
    stats = format_kv_stats(cache, prompt_len, int(gen_ids.shape[0]), elapsed_s)
    return completion, stats


@gpu_decorator
def generate_text(prompt: str, max_new_tokens: int, temperature: float, cache_label: str):
    if not prompt or not prompt.strip():
        return "", "Enter a prompt to generate."
    completion, stats = _run_generate(prompt, max_new_tokens, temperature, cache_label)
    return prompt + completion, stats


@gpu_decorator
def run_passkey_demo(target_len: int, passkey_code: str, cache_label: str):
    code = "".join(ch for ch in str(passkey_code).strip() if ch.isdigit()) or "48291"
    prompt = build_passkey_prompt(target_len, code)
    completion, stats = _run_generate(prompt, max_new_tokens=16, temperature=0.0, cache_label=cache_label)
    hit = code in completion
    verdict = f"PASS — Retrieved `{code}` from chunk 0 (strictly outside 128-token local window)" if hit else f"MISS — Expected `{code}`"
    return f"**Result:** {verdict}\n\n**Model Completion:** `{completion.strip()}`", stats


with gr.Blocks(title="LoomPythia-2.8B-Splice") as demo:
    gr.Markdown(
        """
# LoomPythia-2.8B-Splice (16.65x Global KV Compression)

First open model in the **Splice** series (`2.800B` params, BF16): replaces full quadratic global KV caching (`368.6 KB/tok`) with **Chunk-128 Block-Recurrent Unified Tensor Product Attention** (`22.1 KB/tok`) and a fused **All-Groups Tensor-Core Triton SRAM decode kernel**.
[Model Card](https://huggingface.co/YichengXia/LoomPythia-2.8B-Splice) · [GitHub & Technical Report](https://github.com/xiayicheng3-code/LoomPythia-2.8B-Splice)
"""
    )

    with gr.Tab("Text Generation"):
        prompt_in = gr.Textbox(
            label="Prompt",
            lines=4,
            value="In a distant galaxy, astronomers discovered a repeating radio signal that",
        )
        with gr.Row():
            max_toks = gr.Slider(16, 256, value=64, step=16, label="Max new tokens")
            temp = gr.Slider(0.0, 1.0, value=0.0, step=0.1, label="Temperature (0 = greedy)")
            cache_mode = gr.Dropdown(
                choices=list(CACHE_MODE_MAP.keys()),
                value="factors (16.65x KV, Triton SRAM)",
                label="KV Cache Mode",
            )
        run_btn = gr.Button("Generate", variant="primary")
        text_out = gr.Textbox(label="Generated Text", lines=8)
        stats_out = gr.Markdown(label="KV Cache & Latency Stats")

        gr.Examples(
            examples=[
                ["In a distant galaxy, astronomers discovered a repeating radio signal that", 64, 0.0, "factors (16.65x KV, Triton SRAM)"],
                ["def merge_sort(arr):\n    \"\"\"Sort a list in O(n log n) time.\"\"\"\n", 96, 0.0, "factors (16.65x KV, Triton SRAM)"],
                ["Prove that there are infinitely many prime numbers.\nProof:", 96, 0.0, "partial (6.14x KV, 16/32 GQA layers)"],
            ],
            inputs=[prompt_in, max_toks, temp, cache_mode],
        )
        run_btn.click(generate_text, inputs=[prompt_in, max_toks, temp, cache_mode], outputs=[text_out, stats_out])

    with gr.Tab("Passkey Retrieval (Global TPA Proof)"):
        gr.Markdown(
            "Places a 5-digit passkey inside **chunk 0** (positions `0..127`, strictly outside the 128-token local sliding window) and queries it at the end of the sequence — testing the **16.65x compressed global TPA cache** directly."
        )
        with gr.Row():
            pk_len = gr.Slider(256, 2048, value=1024, step=256, label="Context length (tokens)")
            pk_code = gr.Textbox(value="48291", label="Secret passkey (digits)")
            pk_cache = gr.Dropdown(
                choices=list(CACHE_MODE_MAP.keys()),
                value="factors (16.65x KV, Triton SRAM)",
                label="KV Cache Mode",
            )
        pk_btn = gr.Button("Run Passkey Retrieval", variant="primary")
        pk_out = gr.Markdown()
        pk_stats = gr.Markdown()
        pk_btn.click(run_passkey_demo, inputs=[pk_len, pk_code, pk_cache], outputs=[pk_out, pk_stats])

if __name__ == "__main__":
    demo.launch()
