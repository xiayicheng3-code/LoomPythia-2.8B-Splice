"""Pass-2 H100 correctness gate + throughput benchmark for FastV2 (packed GEMMs + zero-copy KV buf + 1-graph compile)."""

from __future__ import annotations

import asyncio
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HOME"] = "/home/user/.cache/huggingface"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import qualia
from splice.bench_kernels import (
    H100_PEAK_BF16_TFLOPS,
    H100_SPOT_PRICE_HR,
    N_PARAMS_MODEL,
    bench_one_config,
    load_stage2_merged_model,
)
from splice.fast_kernels_v2 import FastV2BlockRecurrentTPALoomPythia


def run_v2_correctness_gate(base_model, eager_ref):
    print("\n=== PASS-2 CORRECTNESS GATE (T=512, 4 chunks, packed GEMMs + zero-copy KV buf + 1-graph compile) ===")
    torch.manual_seed(123)
    ids = torch.randint(10, 40000, (2, 512), device="cuda")

    for p in base_model.parameters():
        p.requires_grad_(True)
    for p in eager_ref.tpa_writer.parameters():
        p.requires_grad_(True)

    # 1. Eager reference
    eager_ref.train()
    eager_ref.zero_grad(set_to_none=True)
    _, pp_eager = eager_ref.forward_logits_and_loss(ids, mode="tpa_recurrent", return_per_pos=True)
    loss_eager = pp_eager.mean()
    loss_eager.backward()
    grads_eager = {
        "tpa_W_ak": eager_ref.tpa_writer.W_ak.weight.grad.detach().float().clone(),
        "tpa_W_r2_bv": eager_ref.tpa_writer.W_r2_bv.weight.grad.detach().float().clone(),
        "L0_W_o": base_model.model.layers[0].loom_mha.W_o.weight.grad.detach().float().clone(),
        "L0_W_r2_q": base_model.model.layers[0].loom_mha.W_r2_q.weight.grad.detach().float().clone(),
        "L30_W_o": base_model.model.layers[30].loom_mha.W_o.weight.grad.detach().float().clone(),
        "L30_ffn_m": base_model.model.layers[30].ffn_m.fc_in.weight.grad.detach().float().clone(),
    }
    eager_ref.zero_grad(set_to_none=True)

    # 2. FastV2 (compiled!)
    v2 = FastV2BlockRecurrentTPALoomPythia(
        base_model,
        tpa_writer=eager_ref.tpa_writer,
        chunk_size=128,
        n_trunk_layers=28,
        n_kv_groups=8,
        use_grad_checkpoint=True,
        compile_layers=True,
        compile_tpa=True,
    )
    v2.train()
    v2.zero_grad(set_to_none=True)
    loss_v2 = v2.forward_loss(ids, mode="tpa_recurrent", block_ckpt_size=4, ce_slice_tokens=256)
    loss_v2.backward()
    grads_v2 = {
        "tpa_W_ak": v2.tpa_writer.W_ak.weight.grad.detach().float().clone(),
        "tpa_W_r2_bv": v2.tpa_writer.W_r2_bv.weight.grad.detach().float().clone(),
        "L0_W_o": base_model.model.layers[0].loom_mha.W_o.weight.grad.detach().float().clone(),
        "L0_W_r2_q": v2.packed_layers[0].packed_r2.weight.grad[:2048].detach().float().clone(),
        "L30_W_o": base_model.model.layers[30].loom_mha.W_o.weight.grad.detach().float().clone(),
        "L30_ffn_m": base_model.model.layers[30].ffn_m.fc_in.weight.grad.detach().float().clone(),
    }
    v2.zero_grad(set_to_none=True)

    dloss = abs(loss_v2.item() - loss_eager.item())
    print(f"Loss eager={loss_eager.item():.6f} | v2={loss_v2.item():.6f} | |dLoss|={dloss:.6f}")
    min_cos = 1.0
    for k in grads_eager:
        ge, gv = grads_eager[k].flatten(), grads_v2[k].flatten()
        cos = F.cosine_similarity(ge, gv, dim=0).item()
        rel = (gv - ge).norm().item() / (ge.norm().item() + 1e-8)
        min_cos = min(min_cos, cos)
        print(f"  grad {k:12s} | cos={cos:.6f} | rel_err={rel:.5f} | norm_e={ge.norm():.3f} norm_v2={gv.norm():.3f}")

    assert dloss < 0.01, f"V2 loss parity failed: {dloss}"
    assert min_cos > 0.995, f"V2 grad parity failed: min_cos={min_cos}"
    print(f"PASS-2 CORRECTNESS GATE PASSED! (|dLoss|={dloss:.6f}, min_grad_cos={min_cos:.6f})")
    return v2, dloss, min_cos


async def main():
    base_model, eager_ref = load_stage2_merged_model()
    v2, dloss, min_cos = run_v2_correctness_gate(base_model, eager_ref)

    # Collect ONLY trainable parameters (packed weights replace frozen originals -> same exact 2.80B count!)
    trainable_params = [p for p in v2.parameters() if p.requires_grad]
    print(f"\nTrainable params in FastV2: {sum(p.numel() for p in trainable_params)/1e9:.3f}B ({len(trainable_params)} tensors)")

    print("\n=== H100 80GB SXM5 PASS-2 BENCHMARK (T=2048, W=128, Full 2.8B Unfrozen, Pure NTP) ===")
    v2.train()
    rows = []
    for B, blk, with_opt in [
        (8, 4, False),
        (8, 4, True),
        (16, 4, False),
        (16, 4, True),
        (16, 8, True),
        (24, 4, True),
    ]:
        tag = "opt" if with_opt else "fwbw"
        try:
            rows.append(
                bench_one_config(
                    f"3_v2_packed_kvbuf_B{B}_blk{blk}_{tag}",
                    lambda ids, _b=blk: v2.forward_loss(ids, mode="tpa_recurrent", block_ckpt_size=_b),
                    trainable_params, B=B, T=2048, n_warmup=2, n_iters=5, include_opt_step=with_opt,
                )
            )
        except torch.cuda.OutOfMemoryError:
            print(f"OOM at v2 B={B} blk={blk} {tag}")
            gc.collect(); torch.cuda.empty_cache()

    tbl = qualia.table("loompythia_kernel_bench")
    receipt = await tbl.write(rows, row_ids=[r["config"] for r in rows])
    await tbl.flush()

    prev = json.loads(Path("preflight/artifacts/kernel_bench_h100.json").read_text())
    prev["v2_dloss"] = dloss
    prev["v2_min_grad_cos"] = min_cos
    prev["rows"].extend(rows)
    Path("preflight/artifacts/kernel_bench_h100.json").write_text(json.dumps(prev, indent=2))
    print("\nUpdated H100 kernel bench table_id =", receipt["table_id"])


if __name__ == "__main__":
    asyncio.run(main())
