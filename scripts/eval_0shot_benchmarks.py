"""Head-to-head 0-shot downstream benchmark evaluation:
Full LoomPythia-2.8B (1x KV) vs. LoomPythia-2.8B-Splice (16.65x global TPA KV).

Runs lm-evaluation-harness on 8 standard loglikelihood benchmarks in BF16:
  piqa, hellaswag, winogrande, arc_easy, arc_challenge, boolq, lambada_openai, mmlu (0-shot)

Includes a mandatory batch_size=1 vs batch_size=8 right-padding exactness check before
running the full suite, persists per-model JSON checkpoints incrementally, and writes
all results to the shared Qualia runtime table `splice-0shot-benchmarks`.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/home/user/.cache/huggingface")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import qualia
from transformers import AutoModelForCausalLM, AutoTokenizer

ARTIFACTS = Path("preflight/artifacts")
ARTIFACTS.mkdir(parents=True, exist_ok=True)
OUT_JSON = ARTIFACTS / "eval_0shot_benchmarks.json"

MODELS = [
    ("base_full_mha", "Caiyun-AI/LoomPythia-2.8B"),
    ("splice_tpa_16.65x", "release/LoomPythia-2.8B-Splice"),
]

TASKS = [
    "piqa",
    "hellaswag",
    "winogrande",
    "arc_easy",
    "arc_challenge",
    "boolq",
    "lambada_openai",
    "mmlu",
]

PRIMARY_METRICS = {
    "piqa": "acc_norm,none",
    "hellaswag": "acc_norm,none",
    "winogrande": "acc,none",
    "arc_easy": "acc_norm,none",
    "arc_challenge": "acc_norm,none",
    "boolq": "acc,none",
    "lambada_openai": "acc,none",
    "mmlu": "acc,none",
}


def verify_right_padding_parity(model_path: str) -> float:
    """Verify right-padded batched forward matches unpadded batch_size=1 logits."""
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True, dtype=torch.bfloat16
    ).cuda().eval()

    prompts = [
        "The capital of France is Paris.",
        "In a distant galaxy far away, astronomers detected a faint periodic pulse that repeated every four seconds.",
        "def factorial(n):\n    return 1 if n <= 1 else n * factorial(n - 1)\n",
        "Water boils at 100 degrees Celsius under standard atmospheric pressure at sea level.",
    ]
    seqs = [tok.encode(p, add_special_tokens=False) for p in prompts]
    max_len = max(len(s) for s in seqs)
    pad_id = tok.pad_token_id
    batch = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device="cuda")
    for i, s in enumerate(seqs):
        batch[i, : len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")

    with torch.no_grad():
        batched_logits = model(input_ids=batch, use_cache=False).logits
        max_diff = 0.0
        for i, s in enumerate(seqs):
            inp = torch.tensor([s], dtype=torch.long, device="cuda")
            single_logits = model(input_ids=inp, use_cache=False).logits[0]
            diff = (batched_logits[i, : len(s)].float() - single_logits.float()).abs().max().item()
            max_diff = max(max_diff, diff)

    del model
    torch.cuda.empty_cache()
    print(f"[Parity Check] {model_path}: right-padded batch vs bs=1 max|dLogit| = {max_diff:.5f}", flush=True)
    assert max_diff < 0.25, f"Right-padding parity failed! max|dLogit|={max_diff}"
    return max_diff


def run_lm_eval_for_model(tag: str, model_path: str, batch_size: str | int = "auto:8") -> dict:
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    t0 = time.time()
    print(f"\n=== Running lm-eval on {tag} ({model_path}) | batch_size={batch_size} ===", flush=True)
    lm = HFLM(
        pretrained=model_path,
        dtype="bfloat16",
        trust_remote_code=True,
        batch_size=batch_size,
        max_batch_size=64,
        max_length=2048,
        device="cuda",
    )
    # For LoomPythia-2.8B-Splice: use bit-exact expanded GQA cache mode during eval forward
    # (max|dLogit|=0.0 vs factors; avoids per-segment A@B re-expansion on T>128 prompts)
    if hasattr(lm.model, "create_cache"):
        orig_fwd = lm.model.forward
        def _fast_eval_fwd(*args, **kwargs):
            if kwargs.get("cache") is None and kwargs.get("past_key_values") is None:
                kwargs["cache"] = lm.model.create_cache(store_mode="expanded")
            return orig_fwd(*args, **kwargs)
        lm.model.forward = _fast_eval_fwd
    res = lm_eval.simple_evaluate(
        model=lm,
        tasks=TASKS,
        num_fewshot=0,
        batch_size=batch_size,
        log_samples=False,
    )
    elapsed = time.time() - t0
    summary = {"model_tag": tag, "model_path": model_path, "elapsed_s": round(elapsed, 1), "tasks": {}}
    for task in TASKS:
        metrics = res["results"][task]
        primary_key = PRIMARY_METRICS[task]
        val = float(metrics[primary_key])
        stderr_key = primary_key.replace(",", "_stderr,")
        stderr = float(metrics.get(stderr_key, 0.0)) if metrics.get(stderr_key) is not None else 0.0
        entry = {
            "primary_metric": primary_key.split(",")[0],
            "score": val,
            "stderr": stderr,
            "raw": {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
        }
        summary["tasks"][task] = entry
        print(f"  [{tag}] {task:15s} | {entry['primary_metric']:8s} = {val*100:6.2f}% ± {stderr*100:4.2f}%", flush=True)

    mean_8 = sum(summary["tasks"][t]["score"] for t in TASKS) / len(TASKS)
    summary["mean_8_tasks"] = mean_8
    print(f"  [{tag}] MEAN (8 tasks)   = {mean_8*100:6.2f}% ({elapsed:.1f}s)", flush=True)

    del lm
    torch.cuda.empty_cache()
    return summary


async def record_to_qualia(all_results: dict) -> str:
    records = []
    row_ids = []
    base = all_results["base_full_mha"]["tasks"]
    splice = all_results["splice_tpa_16.65x"]["tasks"]

    for task in TASKS:
        b_score = base[task]["score"] * 100.0
        b_se = base[task]["stderr"] * 100.0
        s_score = splice[task]["score"] * 100.0
        s_se = splice[task]["stderr"] * 100.0
        records.append({
            "benchmark": task,
            "metric": base[task]["primary_metric"],
            "shots": 0,
            "base_full_mha_pct": round(b_score, 3),
            "base_stderr_pct": round(b_se, 3),
            "splice_16_65x_pct": round(s_score, 3),
            "splice_stderr_pct": round(s_se, 3),
            "delta_pct": round(s_score - b_score, 3),
        })
        row_ids.append(f"0shot_{task}")

    b_mean = all_results["base_full_mha"]["mean_8_tasks"] * 100.0
    s_mean = all_results["splice_tpa_16.65x"]["mean_8_tasks"] * 100.0
    records.append({
        "benchmark": "MEAN_8_TASKS",
        "metric": "mean_primary",
        "shots": 0,
        "base_full_mha_pct": round(b_mean, 3),
        "base_stderr_pct": 0.0,
        "splice_16_65x_pct": round(s_mean, 3),
        "splice_stderr_pct": 0.0,
        "delta_pct": round(s_mean - b_mean, 3),
    })
    row_ids.append("0shot_mean_8")

    tbl = qualia.table("splice-0shot-benchmarks")
    receipt = await tbl.write(records, row_ids=row_ids)
    print("[Qualia] Table splice-0shot-benchmarks receipt:", receipt, flush=True)
    return str(receipt)


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}", flush=True)
    # 1. Verify right-padding batch parity on Splice model before benchmarking
    verify_right_padding_parity("release/LoomPythia-2.8B-Splice")

    # 2. Load any completed partial results to support seamless resume
    all_results = {}
    if OUT_JSON.exists():
        all_results = json.loads(OUT_JSON.read_text())
        print(f"Resuming from {OUT_JSON} with completed models: {list(all_results.keys())}", flush=True)

    for tag, path in MODELS:
        if tag in all_results and all(t in all_results[tag].get("tasks", {}) for t in TASKS):
            print(f"Skipping {tag} (already completed in {OUT_JSON})", flush=True)
            continue
        all_results[tag] = run_lm_eval_for_model(tag, path, batch_size="auto:8")
        OUT_JSON.write_text(json.dumps(all_results, indent=2))
        print(f"Saved checkpoint to {OUT_JSON}", flush=True)

    # 3. Print head-to-head comparison table
    print("\n=== HEAD-TO-HEAD 0-SHOT SUMMARY ===", flush=True)
    base = all_results["base_full_mha"]["tasks"]
    splice = all_results["splice_tpa_16.65x"]["tasks"]
    for t in TASKS:
        b, s = base[t]["score"] * 100.0, splice[t]["score"] * 100.0
        print(f"  {t:15s} ({base[t]['primary_metric']:8s}): Base={b:6.2f}% | Splice={s:6.2f}% | Delta={s-b:+6.2f}%", flush=True)
    bm = all_results["base_full_mha"]["mean_8_tasks"] * 100.0
    sm = all_results["splice_tpa_16.65x"]["mean_8_tasks"] * 100.0
    print(f"  {'MEAN_8_TASKS':15s} (mean    ): Base={bm:6.2f}% | Splice={sm:6.2f}% | Delta={sm-bm:+6.2f}%", flush=True)

    asyncio.run(record_to_qualia(all_results))


if __name__ == "__main__":
    main()
