# LoomPythia-2.8B-Splice

**First open release in the Splice architecture series** — converting [`Caiyun-AI/LoomPythia-2.8B`](https://huggingface.co/Caiyun-AI/LoomPythia-2.8B) into a **16.65x global KV-compressed** Block-Recurrent Unified Tensor Product Attention (TPA) language model (`2.800B` params, BF16) with custom FlashAttention-2 / Triton training and decode kernels.

- **Weights (Hugging Face):** [`YichengXia/LoomPythia-2.8B-Splice`](https://huggingface.co/YichengXia/LoomPythia-2.8B-Splice)
- **Full Technical Report:** [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md)
- **Interactive Quickstart Notebooks (One-Click, Zero Setup):**
  - **GPU (`16.65x` factors + Triton SRAM, T4 `fp16` / L4–H100 `bf16`):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xiayicheng3-code/LoomPythia-2.8B-Splice/blob/main/notebooks/quickstart_demo.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/xiayicheng3-code/LoomPythia-2.8B-Splice/blob/main/notebooks/quickstart_demo.ipynb)
  - **Zero-Queue CPU (pre-expanded `4.00x` 4:1 GQA for fast CPU decode):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xiayicheng3-code/LoomPythia-2.8B-Splice/blob/main/notebooks/quickstart_cpu_demo.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/xiayicheng3-code/LoomPythia-2.8B-Splice/blob/main/notebooks/quickstart_cpu_demo.ipynb)

---

## Headline Results

- **16.65x Global KV Compression:** `22.1 KB/token` across all 32 layers (BF16) vs. `368.6 KB/token` for full 32-head MHA, using a single rank-16 `LoomTPAGlobalKVWriter` (`+24.92M` params, `+0.90%`) reading directly from LoomPythia's shared unrotated post-trunk matrix memory $M_{\text{trunk}} \in \mathbb{R}^{64 \times 80}$ (which already captures `96.5%` of cross-layer value variance).
- **98.8% Four-Domain Long-Range Loss Recovery (`T = 2048`):** After `30M` tokens of pure next-token prediction continued pre-training and cooldown (`86.9` min, `~$4.37` on 1x H100 80GB spot):
  - **4-Domain Mean (`t >= 128`):** `1.5434` (PPL `4.68`) vs. `1.5397` Full LoomPythia-2.8B and `1.8545` SWA-128 (**`98.8%`** gap recovered; ClimbMix `88.9%`, FineMath-3+ `88.5%`, CodeParrot-clean `80.4%`, Cosmopedia-v2 `140.2%`).
  - **Passkey Retrieval (needle in chunk 0, strictly outside SWA-128):** **`100.0%`** at `T = 1024` (`NLL = 0.101`, beating Full `0.123`) and **`93.8%`** at `T = 2048` (`NLL = 0.267`).
- **15.9x Training Throughput Acceleration:** Correctness-gated kernel optimization on 1x H100 80GB SXM5 (`410 -> 6,501 tok/s`, `$40.92 -> $2.58` per `20M` tokens, `|dLoss| = 0.0018`, `min_grad_cos = 0.9991`).
- **98.6% 0-Shot Downstream Retention (`39,160` Examples, BF16):** Across 8 standard 0-shot benchmarks (`PIQA`, `HellaSwag`, `WinoGrande`, `ARC-Easy/Challenge`, `BoolQ`, `LAMBADA`, `MMLU`), Splice achieves **`58.34%`** mean vs. `59.18%` Full LoomPythia (`-0.85%`; beating Base on WinoGrande `+1.66%` and MMLU `+0.60%`, within `1%` on BoolQ `-0.40%`, PIQA `-0.54%`, LAMBADA `-0.95%`).
- **`T = 4096 / 8192` Extrapolation (Raw `s = 1` & Proper YaRN):** With RoPE scaling OFF (`s = 1`), Splice maintains **`100.0%` passkey at `4K`** (`loss 1.3681`) and **`93.8%` at `8K`** (`loss 1.4319`) where Base collapses (`68.8% -> 0.0%`, `loss 1.5891 -> 1.8448`). Under proper partial-RoPE YaRN (`s = 2 / 4`, `full_attn` `mscale`), Splice matches Base closely at `4x` context (`T = 8192`: `loss 1.4036` vs. `1.3874`, `100.0%` passkey at `3.4x` lower NLL `0.066` vs. `0.226`).
- **Fused All-Groups Tensor-Core Triton SRAM Decode:** Zero HBM materialization of global K/V, exact FP32-level parity (`cos = 1.000000`, `max|dLSE| <= 1e-5`, `100.0%` 32-layer CUDA argmax match), running **1.56x–1.76x faster** than Base LoomPythia MHA at long context or batched decode (`B * T > 4,096`) on NVIDIA L4 while using `10x–17x` less KV VRAM.

![Held-out T=2048 long-range loss and WSD recovery trajectory](figures/splice_t2048_recovery.png)
![Standard 0-shot benchmarks and T=4096/8192 extrapolation (Raw vs. Proper YaRN)](figures/splice_0shot_and_longctx.png)

---

## Quickstart (`transformers`)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "YichengXia/LoomPythia-2.8B-Splice"
tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id, trust_remote_code=True, dtype=torch.bfloat16
).cuda().eval()

# Default 16.65x factor cache (auto-uses fused Triton SRAM decode on CUDA)
# Also supports store_mode="partial" (expanded_layers=0..32) and store_mode="expanded" (4.0x)
cache = model.create_cache(store_mode="factors")

inputs = tok("The matrix memory in LoomPythia enables", return_tensors="pt").to("cuda")
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=64, do_sample=False, use_cache=True, cache=cache)
print(tok.decode(out[0], skip_special_tokens=True))
```

Or run the standalone CLI (including the long-context passkey retrieval demo):

```bash
python modeling/infer.py --model-dir YichengXia/LoomPythia-2.8B-Splice --prompt "Explain tensor product attention:"
python modeling/infer.py --model-dir YichengXia/LoomPythia-2.8B-Splice --passkey-demo --passkey-len 512 --cache-mode factors
```

---

## Repository Layout

```
LoomPythia-2.8B-Splice/
├── README.md                              # Project overview & quickstart
├── TECHNICAL_REPORT.md                    # Full scientific report, ablations, & kernel benchmarks
├── figures/                               # Publication figures (T=2048 recovery, H100/L4 kernels)
├── notebooks/                             # One-click Colab / Kaggle GPU & zero-queue CPU quickstart demos
│   ├── quickstart_demo.ipynb              # GPU demo (16.65x factor cache + Triton SRAM, T4 fp16 / bf16)
│   └── quickstart_cpu_demo.ipynb          # Zero-queue CPU demo (pre-expanded 4.00x GQA for fast CPU decode)
├── space/                                 # Ready-to-deploy Gradio ZeroGPU / local web demo (app.py)
├── modeling/                              # Standalone HuggingFace trust_remote_code implementation
│   ├── configuration_loompythia_tpa.py    # LoomPythiaTPAConfig
│   ├── modeling_loompythia_tpa.py         # LoomPythiaTPAForCausalLM & tunable LoomPythiaTPACache
│   ├── triton_tpa_decode.py               # Fused All-Groups Tensor-Core Split-K SRAM decode kernel
│   └── infer.py                           # CLI inference & passkey retrieval demo
├── splice/                                # Surgery, head clustering, fused training kernels, data & eval
│   ├── loom_tpa_surgery.py                # BlockRecurrentTPALoomPythia, LoomTPAGlobalKVWriter, head permutation
│   ├── head_clustering.py                 # Cross-layer V-space diagnostics & 2-opt balanced 8x4 clustering
│   ├── fast_kernels.py                    # Native 4:1 GQA Joint-Softmax FlashAttention-2 & Triton Loom ops
│   ├── fast_kernels_v2.py                 # Packed horizontal GEMMs, zero-copy KV buffer, 4-layer compiled block
│   ├── data_utils.py                      # Single-document T=1024 splits & passkey probe builder
│   ├── data_four_domains.py               # 4-domain T=2048 continued pre-training dataset builder
│   └── eval_utils.py                      # Position-binned LM loss & passkey evaluation
└── scripts/                               # Reproducible training, diagnostics, export & benchmarks
    ├── train_surgery.py                   # KV distillation, frozen warmup, and LoRA alignment
    ├── run_training.py                    # Warmup & LoRA alignment runner
    ├── kl_diagnostics.py                  # Teacher KL vs. NTP gradient alignment diagnostics
    ├── roofline_analysis.py               # Analytical GPU roofline & tokens/$ model
    ├── train_continued_pretrain.py        # 30M-token pure-NTP WSD continued pre-training & cooldown
    ├── export_hf_release.py               # Sharded safetensors HF exporter & 4-part parity verifier
    ├── bench_kernels_v2.py                # H100 training kernel benchmark (packed GEMM & KV buffer)
    ├── bench_kernels_v3.py                # H100 training kernel benchmark (4-layer compiled + strided FA-2)
    └── bench_triton_decode.py             # CUDA Triton Split-K SRAM decode parity & latency benchmark
```

---

## Decode Cache Modes (`model.create_cache(...)`)

All modes produce mathematically equivalent logits (`max|dLogit| = 0.0` on CPU; `cos = 1.000000`, `100.0%` 32-layer CUDA argmax parity):

| Mode | Configuration | Global KV / tok (BF16) | Compression vs. Full MHA | Recommended Use |
|---|---|---:|---:|---|
| **`factors`** | `store_mode="factors"` (`0/32` expanded, Triton SRAM on CUDA) | **22.1 KB/tok** | **16.65x** | Default on GPU; beats Full MHA at `B * T > 4,096` |
| **`partial`** | `store_mode="partial", expanded_layers=k` (`k = 8 / 16 / 24`) | **41.1 / 60.1 / 79.1 KB/tok** | **8.97x / 6.14x / 4.66x** | Tunable speed-vs-RAM trade-off |
| **`expanded`** | `store_mode="expanded"` (`32/32` pre-expanded 4:1 GQA) | **92.2 KB/tok** | **4.00x** | Fastest pure-PyTorch / CPU decode (`T <= 2048`) |

## License & Attribution

- Released under **Apache-2.0**.
- Built on [`Caiyun-AI/LoomPythia-2.8B`](https://huggingface.co/Caiyun-AI/LoomPythia-2.8B) (*LoomFormer*, [arXiv:2611.30634](https://arxiv.org/abs/2611.30634)) and builds on ideas from:
  - **Tensor Product Attention (TPA)** — Zhang et al., NeurIPS 2025 ([arXiv:2501.06425](https://arxiv.org/abs/2501.06425))
  - **The Recurrent Transformer** — Oncescu et al., 2026 ([arXiv:2604.21215](https://arxiv.org/abs/2604.21215))
  - **YOCO (You Only Cache Once)** — Sun et al., NeurIPS 2024 ([arXiv:2405.05254](https://arxiv.org/abs/2405.05254))
  - **HySparse & HySparse2** — Gao, Wei et al., 2026 ([arXiv:2602.03560](https://arxiv.org/abs/2602.03560), [arXiv:2609.26368](https://arxiv.org/abs/2609.26368))
