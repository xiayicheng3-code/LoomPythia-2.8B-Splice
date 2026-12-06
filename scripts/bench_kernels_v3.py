"""Pass-3 H100 benchmark: zero-copy strided FA-2 + zero-recompile B=16 + 4-layer single-graph compile."""

from __future__ import annotations

import asyncio
import gc
import json
import os
import sys
from pathlib import Path

os.environ["HF_HOME"] = "/home/user/.cache/huggingface"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import qualia
from splice.bench_kernels import bench_one_config, load_stage2_merged_model
from splice.fast_kernels_v2 import FastV2BlockRecurrentTPALoomPythia


async def main():
    base_model, eager_ref = load_stage2_merged_model()
    for p in base_model.parameters():
        p.requires_grad_(True)
    for p in eager_ref.tpa_writer.parameters():
        p.requires_grad_(True)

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
    trainable_params = [p for p in v2.parameters() if p.requires_grad]
    v2.train()

    print("\n=== H100 80GB SXM5 PASS-3 BENCHMARK (Zero-Copy Strided FA-2 + 4-Layer Single-Graph, Full 2.8B + AdamW) ===")
    rows = []

    # 1. Zero-copy strided FA-2 + 1-layer compile (no recompile_limit hit!)
    v2.use_4layer_compile = False
    rows.append(
        bench_one_config(
            "4_v3_strided_1layer_B16_opt",
            lambda ids: v2.forward_loss(ids, mode="tpa_recurrent", block_ckpt_size=4),
            trainable_params, B=16, T=2048, n_warmup=2, n_iters=5, include_opt_step=True,
        )
    )

    # 2. Zero-copy strided FA-2 + 4-layer single-graph compiled trunk blocks!
    v2.use_4layer_compile = True
    for B in (16, 20):
        try:
            rows.append(
                bench_one_config(
                    f"5_v3_strided_4layer_B{B}_opt",
                    lambda ids: v2.forward_loss(ids, mode="tpa_recurrent", block_ckpt_size=4),
                    trainable_params, B=B, T=2048, n_warmup=2, n_iters=5, include_opt_step=True,
                )
            )
        except torch.cuda.OutOfMemoryError:
            print(f"OOM at v3 4layer B={B}")
            gc.collect(); torch.cuda.empty_cache()

    tbl = qualia.table("loompythia_kernel_bench")
    receipt = await tbl.write(rows, row_ids=[r["config"] for r in rows])
    await tbl.flush()

    prev = json.loads(Path("preflight/artifacts/kernel_bench_h100.json").read_text())
    prev["rows"].extend(rows)
    Path("preflight/artifacts/kernel_bench_h100.json").write_text(json.dumps(prev, indent=2))
    print("\nUpdated H100 kernel bench table_id =", receipt["table_id"])


if __name__ == "__main__":
    asyncio.run(main())
