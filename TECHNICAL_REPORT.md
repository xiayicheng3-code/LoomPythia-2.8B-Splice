# LoomPythia-2.8B-Splice: 16.65x Global KV Compression via Block-Recurrent Unified Tensor Product Attention

**Series:** Splice (modular LLM architecture synthesis and fused kernel engineering)  
**Model Weights:** [`YichengXia/LoomPythia-2.8B-Splice`](https://huggingface.co/YichengXia/LoomPythia-2.8B-Splice) (`2.800B` parameters, BF16)  
**Code & Kernels:** [`xiayicheng3-code/LoomPythia-2.8B-Splice`](https://github.com/xiayicheng3-code/LoomPythia-2.8B-Splice)  
**Base Model:** [`Caiyun-AI/LoomPythia-2.8B`](https://huggingface.co/Caiyun-AI/LoomPythia-2.8B)

---

## Abstract

Converting a pretrained multi-head attention (MHA) language model to strongly compressed key-value (KV) caching usually requires either retraining from scratch or accepting large long-context degradation. We show that **LoomPythia-2.8B**, a 32-layer LoomFormer whose 1,024 attention heads read values and semantic keys from a shared unrotated per-token matrix memory $M_t \in \mathbb{R}^{64 \times 80}$, naturally supports cross-layer KV factorization: post-trunk $M_{\text{trunk}}$ captures **96.5%** of cross-layer value variance and **97.8%** of semantic-key variance across all 1,024 heads, and a rank-16 basis captures **89.1%** of value variance (compared with **41.2%** for an independently rotated MHA control).

Building on this property, we introduce **LoomPythia-2.8B-Splice**, a `2.800B`-parameter surgery and continued pre-training adaptation that replaces quadratic full-sequence KV caching with **Chunk-128 Block-Recurrent Unified Tensor Product Attention (TPA)** over 4:1 similarity-grouped KV heads (`R_K = R_V = 16`, `+24.92M` parameters, **16.65x** global KV compression: `22.1 KB/token` in BF16 across all 32 layers vs. `368.6 KB/token` for full MHA). After **30M tokens** of pure next-token prediction (NTP) continued pre-training and cooldown at `T = 2048` (`86.9` minutes, ~$4.37 on a single H100 80GB spot GPU, enabled by a **15.9x** custom kernel speedup from `410` to `6,501 tok/s`), LoomPythia-2.8B-Splice recovers **98.8%** of the four-domain long-range (`t >= 128`) cross-entropy loss gap relative to a sliding-window baseline (`1.5434` vs. `1.5397` full baseline and `1.8545` SWA-128), achieves **100.0%** passkey retrieval at `T = 1024` (`NLL = 0.101`) and **93.8%** at `T = 2048` (`NLL = 0.267`), and pairs with an All-Groups Tensor-Core Triton SRAM decode kernel that runs **1.56x–1.76x faster** than full MHA at long contexts or batched decode (`B * T > 4,096`) without pre-expanding the KV cache.

---

## 1. Motivation: Why LoomPythia Fits Unified Cross-Layer TPA

Standard multi-head Transformers store an independent `(K, V)` pair for every head in every layer. For a 32-layer, 32-head model with key width `d_qk = 100` (`d = 80` semantic + `r_dim = 20` rotary) and value width `d_v = 80`, full MHA requires `32 * 32 * (100 + 80) = 184,320` BF16 values (`368.6 KB`) per token. Compressing across layers in a standard Transformer fails because each layer's value projection $W_V^{(\ell)}$ operates in its own rotated coordinate frame.

**LoomPythia-2.8B** (`Caiyun-AI/LoomPythia-2.8B`) breaks that symmetry. Every token carries an unrotated matrix memory $M_t \in \mathbb{R}^{64 \times 80}$ across layers. All 32 layers read their value vectors $v_t^{(\ell, h)} \in \mathbb{R}^{80}$ and semantic key slices $k_{\text{sem}, t}^{(\ell, h)} \in \mathbb{R}^{80}$ directly as linear combinations of the 64 rows of $M_t$, while only a 20-dimensional rotary slice $k_{\text{rot}, t}^{(\ell, h)} \in \mathbb{R}^{20}$ is projected from the residual stream and rotated with RoPE.

Before modifying any weights, we measured how much of the 1,024-head KV space across all 32 layers lies inside a single shared low-rank basis extracted after trunk layer 28 (`M_trunk`, evaluated on 16 held-out single-document sequences of length `T = 1024` from ClimbMix):

| Subspace Diagnostic (1,024 heads across 32 layers) | Variance Explained ($R^2$) | Interpretation |
|---|---:|---|
| LoomPythia values $V$ projected onto 64-slot $M_{\text{trunk}}$ | **0.9647** | Nearly all cross-layer value content already lives in post-trunk $M_{\text{trunk}}$ |
| LoomPythia values $V$ in rank-16 SVD basis | **0.8908** | Strong low-rank compressibility across all 32 layers simultaneously |
| Random per-head rotated MHA control (rank-16 SVD) | `0.4119` | Standard rotated MHA loses >58% of cross-layer variance at rank 16 |
| LoomPythia semantic keys $K_{\text{sem}}$ onto $M_{\text{trunk}}$ | **0.9777** | Semantic keys share the same unrotated matrix memory |
| LoomPythia semantic keys $K_{\text{sem}}$ in rank-16 SVD | **0.9295** | Rank 16 captures 93.0% of all 1,024 heads' semantic keys |
| LoomPythia rotary keys $K_{\text{rot}}$ (`r_dim = 20`) in rank-8 SVD | **0.7336** | Rotary keys are low-dimensional; rank 16 reaches `R^2 = 0.869` after distillation |

Because $M_{\text{trunk}}$ already concentrates 96.5% of value variance and 97.8% of semantic-key variance in one shared coordinate space, a single unified writer placed after layer 28 can compress the global KV cache of all 32 layers simultaneously.

---

## 2. Architecture: Chunk-128 Block-Recurrent Unified TPA-KV

LoomPythia-2.8B-Splice keeps the full `2,775.3M`-parameter LoomPythia-2.8B backbone (`32` layers, `D = 2560`, `32` query heads, `d = 80`, `r_dim = 20`, `d_k = 64`) and splits attention strictly into a **local sliding window** and a **compressed global memory** merged via exact joint softmax:

1. **Strictly-Causal Local Sliding Window (`W = 128`, 32-head MHA):** For query position $t$, positions $\max(0, t - 127) \le s < t$ use the model's exact 32-head local keys and values. During streaming inference this requires only an $O(1)$ ring buffer of 127 tokens per layer (`~47 MB` total regardless of sequence length).
2. **Per-Layer Similarity-Clustered 4:1 GQA Head Permutation:** For global memory ($s \le t - 128$), the 32 query heads in each layer are partitioned into `H_kv = 8` groups of `4` heads. Contiguous grouping (`0..3`, `4..7`, ...) mixes orthogonal heads (mean intra-group K/V cosine similarity `0.007`) and performs worse zero-shot on long-range loss (`2.4488`) than dropping global attention altogether (`SWA-128 = 2.4471`). Applying a balanced 2-opt swap search on K/V cosine similarity per layer raises intra-group similarity from `0.007` to **`0.325`** (`0.385` for K, `0.265` for V) and improves zero-shot oracle 4:1 GQA long-range loss to `2.4354`. Permuting head indices identically across all attention and Loom read/write projections preserves the exact function of the base model before surgery.
3. **Unified Rank-16 Global TPA Writer (`LoomTPAGlobalKVWriter`, `+24.92M` params, `+0.90%`):** Placed once after trunk layer 28 (leaving 4 coda layers `28..31` for output refinement), the writer maps post-trunk hidden state $x_{\text{trunk}}$ and matrix memory $M_{\text{trunk}}$ into compact rank-16 tensor-product factors for every committed token $s$:
   - Shared semantic value basis $B_V(s) \in \mathbb{R}^{16 \times 80}$ and semantic key basis $B_{K,\text{sem}}(s) \in \mathbb{R}^{16 \times 80}$, read directly from $M_{\text{trunk}}$ via Loom-style memory reads (zero extra rotation).
   - Shared rotary key basis $B_{K,\text{rot}}(s) \in \mathbb{R}^{16 \times 20}$, projected from $x_{\text{trunk}}$, normalized with per-factor RMSNorm, and rotated with RoPE before concatenation into $B_K(s) \in \mathbb{R}^{16 \times 100}$.
   - Per-layer, per-group scalar mixing coefficients $A_K(s), A_V(s) \in \mathbb{R}^{16 \times 32 \times 8}$ projected from $x_{\text{trunk}}$.
   For any layer $\ell \in \{0..31\}$ and KV group $h \in \{0..7\}$, global keys and values reconstruct as:
   $$K^{(\text{glob})}_{\ell, h}(s) = \sum_{r=1}^{16} A_{K, \ell, h, r}(s)\, B_{K, r}(s), \qquad V^{(\text{glob})}_{\ell, h}(s) = \sum_{r=1}^{16} A_{V, \ell, h, r}(s)\, B_{V, r}(s).$$
   Because a token at position $s$ is only attended globally by future queries $t \ge s + 128$, trunk layers $0..27$ can process each 128-token chunk completely in parallel before committing that chunk's global factors—giving a strictly causal, block-recurrent recurrence with zero chunk-boundary leakage and exact parity between chunked prefill and streaming single-token decode.
4. **KV Cache Memory Accounting (BF16, across all 32 layers):**
   - Full LoomPythia-2.8B MHA: `32 * 32 * 180 = 184,320` floats/token (`368.6 KB/tok`).
   - LoomPythia-2.8B-Splice global TPA factors: `16 * (32 * 8 + 100) + 16 * (32 * 8 + 80) = 11,072` floats/token (`22.1 KB/tok`) — **16.65x global KV compression**.

---

## 3. Training Methodology and Empirical Diagnostics

### 3.1 Four-Stage Surgery and Continued Pre-Training Pipeline

| Training Stage | Trainable Parameters | Objective & Data | Tokens / Steps | Purpose |
|---|---|---|---|---|
| **1. KV Distillation Warmup** | `LoomTPAGlobalKVWriter` only (`24.92M`) | Cosine + MSE regression onto clustered teacher global K/V (ClimbMix `T=1024`) | `200` steps | Align factor subspace (`R^2`: `0.869` $K_{\text{rot}}$, `0.833` $K_{\text{sem}}$, `0.708` $V$) |
| **2. Frozen-Backbone Recurrent Warmup** | `LoomTPAGlobalKVWriter` only (`24.92M`) | Chunk-128 end-to-end recurrent KL + NTP (ClimbMix `T=1024`) | `164K` tok (`40` steps) | Teach writer end-to-end attention routing (`31.2%` long-range gap recovered) |
| **3. LoRA Attention Alignment** | Writer + LoRA-r16 on attention/Loom projections (`~109M`) | Chunk-128 recurrent KL + NTP (ClimbMix `T=1024`) | `655K` tok (`200` steps) | Adapt queries and Loom reads to compressed global KV (`60.4%` gap, `100%` `T=1024` passkey) |
| **4. Full-Model Continued Pre-Training & Cooldown** | Full `2.800B` unfrozen (LoRA merged; differential LR `1.5e-4` Attn/Loom/TPA vs. `3.0e-5` FFN/Embed/LM) | **100% pure NTP**, Warmup-Stable-Decay (`20M` continued pre-train + `10M` cooldown across 4 domains at `T=2048`) | **`30.0M` tok** (`366` steps × `81,920` tok/step) | Recover full `T=2048` multi-domain accuracy without teacher-distillation bias |

### 3.2 Why Stage 4 Uses Pure NTP Instead of Teacher KL Distillation

Before launching the `30M`-token run, we ran a gradient-alignment diagnostic on the Stage-3 checkpoint comparing uniform teacher KL divergence (against the 2020-era base LoomPythia-2.8B teacher) with true next-token prediction gradients across four domains:

- On **ClimbMix**, **FineMath-3+**, and **CodeParrot-clean**, teacher KL aligns positively with true NTP gradients (`cos = +0.740`, `+0.866`, `+0.743` on the TPA writer) and lowers gradient variance by `1.75x–4.89x`.
- On **Cosmopedia-v2** (modern synthetic textbooks), teacher KL **reverses direction** against true NTP (`cos = -0.384` on the TPA writer, `-0.571` on attention LoRA), because the base teacher is poorly calibrated on this distribution (`50.7%` of tokens already had lower student loss than teacher loss, and teacher entropy `1.72` exceeded teacher cross-entropy `1.56`).
- Token-level selective KL gating (masking tokens where the student outperformed the teacher) severely degraded gradient alignment across all domains (`+0.740 -> +0.269` on ClimbMix).

Accordingly, Stage 4 dropped KL distillation entirely and trained with **100% pure NTP** across a four-domain mixture (`40%` ClimbMix, `20%` FineMath-3+, `20%` CodeParrot-clean, `20%` Cosmopedia-v2 for the first `20M` tokens, shifting to `20% / 30% / 25% / 25%` during the final `10M`-token linear cooldown from `1.5e-4` to `1.0e-5`). Training sequences for ClimbMix and CodeParrot-clean were single documents (`T = 2048`); FineMath-3+ and Cosmopedia-v2 packed documents of `>= 768` tokens separated by `<|endoftext|>`. All validation splits remained strictly single-document sequences with zero cross-document boundaries (`n = 40` per domain at `T = 2048`, `n = 64` ClimbMix at `T = 1024`).

---

## 4. Evaluation Results

![Held-out T=2048 long-range loss and WSD recovery trajectory](figures/splice_t2048_recovery.png)

*Figure 1: Held-out single-document `T = 2048` cross-entropy loss over long-range positions (`t >= 128`, left) and gap recovery relative to SWA-128 across 30M continued pre-training and cooldown tokens (right) at 16.65x global KV compression.*

### 4.1 Four-Domain Long-Range Language Modeling (`T = 2048` and `T = 1024`)

We define **long-range gap recovery** on positions `t >= 128` (where global memory is active) as:
$$\text{Recovery} = \frac{\mathcal{L}_{\text{SWA-128}} - \mathcal{L}_{\text{Splice}}}{\mathcal{L}_{\text{SWA-128}} - \mathcal{L}_{\text{Full}}}.$$

| Benchmark (`t >= 128`, single-doc held-out) | Full LoomPythia-2.8B (`1x` KV) | SWA-128 (`0` global KV) | After Warmup (`0M` NTP) | Continued Pre-train (`20M` NTP) | **LoomPythia-2.8B-Splice (`30M` NTP, `16.65x` KV)** | Gap Recovered |
|---|---:|---:|---:|---:|---:|---:|
| **ClimbMix** (`T=2048`, n=40) | `2.0929` | `2.3594` | `2.1945` | `2.1465` | **`2.1226`** (PPL `8.35`) | **88.9%** |
| **FineMath-3+** (`T=2048`, n=40) | `1.7449` | `2.1345` | `1.9332` | `1.8228` | **`1.7898`** (PPL `5.99`) | **88.5%** |
| **CodeParrot-clean** (`T=2048`, n=40) | `0.8746` | `1.1797` | `1.0308` | `0.9613` | **`0.9344`** (PPL `2.55`) | **80.4%** |
| **Cosmopedia-v2** (`T=2048`, n=40) | `1.4464` | `1.7444` | `1.5940` | `1.3686` | **`1.3267`** (PPL `3.77`) | **140.2%** |
| **4-Domain Mean (`T=2048`, `t >= 128`)** | **`1.5397`** | **`1.8545`** | `1.6881` | `1.5748` | **`1.5434`** (PPL `4.68`) | **98.8%** |
| **4-Domain Mean (`T=2048`, `t >= 1024`)** | `1.4963` | `1.8821` | `1.6901` | `1.5498` | **`1.5176`** (PPL `4.56`) | **94.5%** |
| **ClimbMix (`T=1024`, n=64)** | `2.2665` | `2.4476` | `2.3380` | `2.3440` | **`2.3195`** (PPL `10.17`) | **70.5%** |

*Scope note on the 98.8% mean figure:* On Cosmopedia-v2, pure-NTP continued pre-training improves the model by `-0.120` nats beyond the base LoomPythia-2.8B teacher (`140.2%` recovery) due to domain adaptation as well as KV recovery. Across the three non-synthetic domains where the base model is already well-trained (ClimbMix, FineMath-3+, CodeParrot-clean), true compression recovery is **`80.4%–88.9%`** (and **`94.5%`** on the far half of the context `t >= 1024`).

### 4.2 Long-Context Passkey Retrieval (Needle in Chunk 0, Strictly Outside SWA-128)

A 5-digit passkey is placed inside chunk 0 (`positions 0..127`) and queried at the end of the sequence (`n = 32` held-out samples per length), forcing 100% reliance on the compressed global TPA memory:

| Passkey Benchmark (`n = 32`) | Full LoomPythia-2.8B (`1x` KV) | SWA-128 (`0` global KV) | After Warmup (`0M`) | Continued Pre-train (`20M`) | **LoomPythia-2.8B-Splice (`30M`, `16.65x`)** |
|---|---:|---:|---:|---:|---:|
| **`T = 1024`** Exact Acc (Mean NLL) | `100.0%` (`0.123`) | `0.0%` (`8.791`) | `96.9%` (`0.156`) | `100.0%` (`0.077`) | **`100.0%` (`0.101`)** |
| **`T = 2048`** Exact Acc (Mean NLL) | `100.0%` (`0.135`) | `0.0%` (`9.171`) | `78.1%` (`0.584`) | `96.9%` (`0.220`) | **`93.8%` (`0.267`)** |

### 4.3 Standard 0-Shot Downstream Benchmarks (`39,160` Examples, BF16)

Evaluated head-to-head via `lm-evaluation-harness` (`v0.4.13`, `bfloat16`, zero-shot; right-padding batch exactness verified at `max|dLogit| = 0.227` vs. `batch_size = 1`):

![Standard 0-shot downstream benchmarks and T=4096/8192 extrapolation (Raw vs. Proper YaRN)](figures/splice_0shot_and_longctx.png)

*Figure 2: (Left) Head-to-head 0-shot accuracy across 8 standard downstream benchmarks (`39,160` examples, BF16). (Right) Position-binned `T = 8,192` cross-entropy loss across `128–1K`, `1K–2K`, `2K–4K`, and `4K–8K` under raw RoPE (`s = 1`) and proper partial-RoPE YaRN (`s = 4`), highlighting Base's raw-RoPE collapse (`2.07` nats, `0%` passkey) and the YaRN `4K–8K` crossover (`1.30` Base vs. `1.38` Splice, both `100%` passkey).*

| Benchmark (`0-shot`, BF16) | Metric | Examples | Full LoomPythia-2.8B (`1x` KV) | **LoomPythia-2.8B-Splice (`16.65x` KV)** | Delta |
|---|---|---:|---:|---:|---:|
| **PIQA** | `acc_norm` | `1,838` | `74.97%` ± `1.01%` | `74.43%` ± `1.02%` | `-0.54%` |
| **HellaSwag** | `acc_norm` | `10,042` | `65.88%` ± `0.47%` | `63.83%` ± `0.48%` | `-2.05%` |
| **WinoGrande** | `acc` | `1,267` | `63.69%` ± `1.35%` | **`65.35%`** ± `1.34%` | **`+1.66%`** |
| **ARC-Easy** | `acc_norm` | `2,376` | `63.34%` ± `0.99%` | `60.56%` ± `1.00%` | `-2.78%` |
| **ARC-Challenge** | `acc_norm` | `1,172` | `36.43%` ± `1.41%` | `34.13%` ± `1.39%` | `-2.30%` |
| **BoolQ** | `acc` | `3,270` | `65.72%` ± `0.83%` | `65.32%` ± `0.83%` | `-0.40%` |
| **LAMBADA (OpenAI)** | `acc` | `5,153` | `71.94%` ± `0.63%` | `70.99%` ± `0.63%` | `-0.95%` |
| **MMLU (0-shot, 57 subj.)** | `acc` | `14,042` | `31.48%` ± `0.39%` | **`32.08%`** ± `0.39%` | **`+0.60%`** |
| **8-Task Mean** | mean | **`39,160`** | **`59.18%`** | **`58.34%`** (`98.6%` retained) | **`-0.85%`** |

Across all 8 benchmarks, `LoomPythia-2.8B-Splice` retains **`98.6%`** of Base's mean accuracy (`-0.85%` absolute), improves on **WinoGrande (`+1.66%`)** and **MMLU (`+0.60%`)**, and stays within `1%` on **BoolQ (`-0.40%`)**, **PIQA (`-0.54%`)**, and **LAMBADA (`-0.95%`)**. Notably, the `-2.0%` to `-2.8%` drops appear on short-context multiple-choice tasks (`HellaSwag`, `ARC-Easy`, `ARC-Challenge`) whose prompts mostly stay below `W = 128` (exact local MHA), indicating modest distribution shift from the 30M-token continued pre-training mixture rather than global KV compression loss.

### 4.4 Long-Context Extrapolation (`T = 4096` and `T = 8192`: Raw RoPE vs. Proper YaRN)

We evaluate strictly non-overlapping held-out single-document sequences from ClimbMix and CodeParrot-clean (`n = 32` at `T = 4096`, `n = 16` at `T = 8192`) and chunk-0 passkey retrieval (`n = 32` at `T = 2048/4096`, `n = 16` at `T = 8192`) under two regimes:
1. **Raw RoPE (`s = 1`, `base_timescale = 10,000`):** No inference-time RoPE modification (zero short-context penalty).
2. **Proper Partial-RoPE YaRN (Peng et al., ICLR 2024; `dim = 20`, `L_orig = 2048`, `beta_fast = 32`, `beta_slow = 1`):** Keeps high-frequency pairs `0..2` unstretched, linearly ramps pairs `3..6`, and interpolates low-frequency pairs `7..9` by `1/s`, with a pilot-verified `full_attn` temperature multiplier (`q_norm * mscale^2`, where `mscale = 0.1 ln(s) + 1`, outperforming `rope_only` by `-0.036` nats on `[2k–4k]` in a `T = 4096` pilot).

| Context & RoPE Regime | Model | `loss (t >= 128)` (PPL) | `[2k–4k]` Loss | `[4k–8k]` Loss | Passkey Exact | Passkey NLL |
|---|---|---:|---:|---:|---:|---:|
| **`T = 2048` Raw (`s = 1`)** | Full LoomPythia-2.8B (`1x`) | — | — | — | `100.0%` | `0.151` |
| **`T = 2048` Raw (`s = 1`)** | **Splice (`16.65x` KV)** | — | — | — | **`100.0%`** | **`0.085`** |
| **`T = 4096` Raw (`s = 1`)** | Full LoomPythia-2.8B (`1x`) | `1.5891` (`4.90`) | `1.6749` | — | `68.8%` | `1.246` |
| **`T = 4096` Raw (`s = 1`)** | **Splice (`16.65x` KV)** | **`1.3681`** (`3.93`) | **`1.3140`** | — | **`100.0%`** | **`0.081`** |
| **`T = 4096` YaRN (`s = 2`)** | Full LoomPythia-2.8B (`1x`) | `1.4208` (`4.14`) | `1.3411` | — | `100.0%` | `0.172` |
| **`T = 4096` YaRN (`s = 2`)** | **Splice (`16.65x` KV)** | **`1.3547`** (`3.88`) | **`1.2835`** | — | **`100.0%`** | **`0.086`** |
| **`T = 8192` Raw (`s = 1`)** | Full LoomPythia-2.8B (`1x`) | `1.8448` (`6.33`) | `1.6772` | `2.0656` | `0.0%` | `5.261` |
| **`T = 8192` Raw (`s = 1`)** | **Splice (`16.65x` KV)** | **`1.4319`** (`4.19`) | **`1.3808`** | **`1.4381`** | **`93.8%`** | **`0.167`** |
| **`T = 8192` YaRN (`s = 4`)** | Full LoomPythia-2.8B (`1x`) | **`1.3874`** (`4.00`) | `1.3910` | **`1.2972`** | `100.0%` | `0.226` |
| **`T = 8192` YaRN (`s = 4`)** | **Splice (`16.65x` KV)** | `1.4036` (`4.07`) | **`1.3666`** | `1.3793` | **`100.0%`** | **`0.066`** |

Two findings stand out:
- **Without YaRN (`s = 1`):** Full LoomPythia-2.8B degrades past `2K` (`68.8%` at `4K`, collapsing to `0.0%` passkey and `2.0656` `[4k–8k]` loss at `8K`), whereas `LoomPythia-2.8B-Splice` retains **`100.0%` passkey at `4K`** (`NLL 0.081`) and **`93.8%` at `8K`** (`NLL 0.167`, `[4k–8k]` loss `1.4381`) with zero RoPE scaling and zero short-context YaRN tax.
- **With proper YaRN (`s = 2 / 4`):** Both models extrapolate cleanly (dramatically outperforming naive NTK base scaling, which scored `1.5110` on Base at `T = 8192`). At `T = 8192` (`4x` training length), `16.65x`-compressed Splice tracks Full 32-head MHA within **`+0.016` nats** (`1.4036` vs. `1.3874`, PPL `4.07` vs. `4.00`) while achieving **`100.0%` passkey at `3.4x` lower NLL** (`0.066` vs. `0.226`).

---

## 5. Systems & Kernel Engineering: 15.9x Training Speedup and Fused Triton SRAM Decode

![H100 training kernel speedup and NVIDIA L4 32-layer decode latency crossover](figures/splice_kernels_and_decode.png)

*Figure 3: (Left) Correctness-gated training throughput scaling on 1x H100 80GB SXM5 (`T = 2048`, full `2.8B` unfrozen). (Right) Real 32-layer attention + TPA writer decode latency on NVIDIA L4 without KV pre-expansion, crossing Base LoomPythia MHA at `B * T = 4,096`.*

### 5.1 Training Kernel Refinement (H100 80GB SXM5, `T = 2048`)

Naive eager PyTorch training of the recurrent chunk-128 graph ran at only `410 tok/s` (`$40.92` per 20M tokens at `$3.02/hr` H100 spot) due to high HBM traffic (`180.8 MB/tok`) and hundreds of small Loom matrix-memory ops. Three correctness-gated refinement stages (`|dLoss| = 0.0018`, `min_grad_cos = 0.9991` vs. eager reference) raised throughput **15.9x** to **`6,501 tok/s`** (`$2.58` per 20M tokens, completing the entire `30M`-token Stage 4 run in `86.9` minutes for `~$4.37`):

| H100 80GB SXM5 Configuration (`T = 2048`) | Batch Size | Throughput (`tok/s`) | Peak VRAM | Cost / 20M tok (H100 Spot) |
|---|---:|---:|---:|---:|
| Eager PyTorch baseline | `2` | `410` | `18.8 GB` | `$40.92` |
| + Native 4:1 GQA Joint-Softmax FlashAttention-2 + Triton Loom M-ops | `16` | `3,500` | `76.4 GB` | `$4.79` |
| + Stateless `torch.compile` + chunked cross-entropy | `16` | `5,241` | `75.8 GB` | `$3.20` |
| + Packed horizontal Attn/Loom GEMMs (`17 -> 3`) + zero-copy $O(M)$ Global KV buffer (`-20 GB` VRAM) | `16` | `5,376` | `67.2 GB` | `$3.12` |
| + Zero-copy strided FlashAttention-2 + 4-layer single-graph compilation (full AdamW step) | **`20`** | **`6,501`** | **`75.7 GB`** | **`$2.58`** |

### 5.2 Inference Decode Speed: Fused All-Groups Tensor-Core SRAM Kernel vs. Partial GQA Expansion

A central architectural trade-off for 4:1 GQA TPA decode (`T_q = 1`) is contraction order. Because $B_K(s) \in \mathbb{R}^{16 \times 100}$ and $B_V(s) \in \mathbb{R}^{16 \times 80}$ are dynamic per-token tensors (unlike MLA's static $W_{UK}$), contracting $Q$ (32 heads) directly with $B_K^T$ costs `185,344` FLOPs/token/layer—**3.2x more FLOPs** than reconstructing the 8 GQA KV heads via $A_K B_K$ and $A_V B_V$ (`57,600` FLOPs/token/layer).

To get the lower FLOP count *without* paying the HBM round-trip of writing reconstructed `[B, 8, T, 180]` tensors to memory, we implemented an **All-Groups Tensor-Core Split-K Triton decode kernel** (`modeling/triton_tpa_decode.py`):
- Each Split-K threadblock processes **all 8 GQA groups together** over its token slice (`grid = (B, NUM_SPLITS)`), loading shared `B_K[s]` and `B_V[s]` from HBM **once across all 8 groups** (8x less HBM traffic than a 1-group-per-block kernel) and reconstructing `K_s = A_K[s] @ B_K[s]` and `V_s = A_V[s] @ B_V[s]` strictly in registers/SRAM via BF16 Tensor-Core `tl.dot` (`out_dtype = fp32`).
- Stage-2 reduction merges Split-K partials with exact FP32 `logsumexp`, matching the FP32 reference to **`cos = 1.000000`**, **`max|dLSE| <= 1e-5`**, and **100.0% 32-layer end-to-end CUDA argmax parity**.
- On NVIDIA L4, the kernel runs **2.15x–5.65x faster** than unfused PyTorch factor decode (`2.40 ms` vs. `13.56 ms` at `B = 8, T = 8192`).

Comparing real 32-layer decode latency (32-layer attention + 1-token TPA writer, without pre-expansion) against Base LoomPythia-2.8B full 32-head MHA:

| Device & Config | Base LoomPythia MHA (`1.0x` KV) | **Splice `factors` (No Pre-Expand, `16.65x` KV)** | Speed vs. Base |
|---|---:|---:|---|
| **GPU (L4)** `B = 1, T = 2048` | `4.34 ms` (`1.07 GB`) | `8.62 ms` (`0.11 GB`) | `1.98x` slower attn (`+4.3 ms`) |
| **GPU (L4)** `B = 1, T = 4096` | `8.46 ms` (`2.15 GB`) | `8.80 ms` (`0.15 GB`) | **~Break-even (`1.04x`)** |
| **GPU (L4)** `B = 1, T = 8192` | `16.63 ms` (`4.29 GB`) | **`10.63 ms` (`0.25 GB`)** | **`1.56x` faster** (`17x` less KV) |
| **GPU (L4)** `B = 8, T = 2048` | `36.73 ms` (`8.59 GB`) | **`22.87 ms` (`0.87 GB`)** | **`1.61x` faster** (`10x` less KV) |
| **GPU (L4)** `B = 8, T = 4096` | `73.03 ms` (`17.18 GB`) | **`41.60 ms` (`1.24 GB`)** | **`1.76x` faster** (`14x` less KV) |
| **CPU (8 vCPU)** `B = 1, T = 2048` | `104.3 ms` (Est. E2E `936 ms`) | `493.2 ms` (Est. E2E `1,325 ms`) | `1.42x` slower E2E |
| **CPU (8 vCPU)** `B = 1, T = 4096` | `1,406.1 ms` (Est. E2E `2,238 ms`) | **`550.0 ms` (Est. E2E `1,382 ms`)** | **`1.62x` faster E2E** |

For latency-critical CPU or short-context `B = 1` serving, `LoomPythiaTPACache` also exposes a smooth **partial GQA expansion** knob (`store_mode="partial", expanded_layers=k` for any `k in 0..32`, or `store_mode="expanded"` for `4.00x` compression), verified at bit-for-bit `0.000000` logit parity across `k = 0, 8, 16, 24, 32`.

---

## 6. Limitations and Scope

1. **Extrapolation past `T = 8192`:** Zero-shot extrapolation has been verified up to `T = 8192` (`4x` training length) under both raw RoPE (`s = 1`) and proper partial-RoPE YaRN (`s = 2 / 4`), where Splice trails Full MHA by `+0.016` nats overall (`+0.082` nats on `[4k–8k]`); ultra-long regimes (`T = 16384+`) and native `T >= 4096` continued pre-training remain future work.
2. **Modest short-context commonsense drift (`-0.85%` 8-task mean):** Across 8 standard 0-shot benchmarks (`39,160` examples), Splice retains `98.6%` of Base accuracy (`58.34%` vs. `59.18%`), with small drops concentrated on short-context `ARC` and `HellaSwag` (`-2.05%` to `-2.78%`) attributable to the `30M`-token four-domain CPT mix rather than global KV compression. Generative math/reasoning benchmarks (e.g., GSM8K, HumanEval) remain to be added.
3. **Eager Python backbone overhead at `B = 1`:** While the 32-layer Triton global attention kernel totals only `~5 ms` at `B = 1, T = 2048`, eager HuggingFace PyTorch execution of LoomPythia's 32 layers is still Python-dispatch bound (`~237 ms/tok` on L4); CUDA-graph capture or a compiled C++/vLLM decode engine is needed to realize full end-to-end single-stream speedups.
4. **Cosmopedia-v2 domain shift:** The `98.8%` four-domain mean recovery includes domain-adaptation gains on Cosmopedia-v2 (`140.2%`); on the three non-synthetic domains, pure compression recovery is `80.4%–88.9%`.

---

## 7. References & Attribution

LoomPythia-2.8B-Splice synthesizes ideas from several foundational works on block-recurrent memory, single-cache cross-layer KV sharing, low-rank KV factorization, and rewirable matrix-memory attention:

- **LoomFormer / LoomPythia-2.8B:** Da Xiao, Qingye Meng, Shengping Li, and Xingyuan Yuan. *Rewirable Circuits in Transformers with Loom Attention.* [arXiv:2611.30634](https://arxiv.org/abs/2611.30634) · [`Caiyun-AI/LoomPythia-2.8B`](https://huggingface.co/Caiyun-AI/LoomPythia-2.8B). Provides the pretrained `2.78B` base checkpoint, the unrotated cross-layer matrix memory $M_t \in \mathbb{R}^{64 \times 80}$, and the reference Triton Loom MWrite kernel.
- **Tensor Product Attention (TPA):** Yifan Zhang et al. *Tensor Product Attention Is All You Need.* NeurIPS 2025, [arXiv:2501.06425](https://arxiv.org/abs/2501.06425). Introduces contextual low-rank tensor factorization (`A`, `B`) of activations compatible with RoPE for compact KV caching.
- **The Recurrent Transformer:** Costin-Andrei Oncescu, Depen Morwani, Samy Jelassi, Alexandru Meterez, Mujin Kwun, and Sham Kakade. *The Recurrent Transformer: Greater Effective Depth and Efficient Decoding.* [arXiv:2604.21215](https://arxiv.org/abs/2604.21215). Introduces writing growing per-token persistent KV caches from deeper/post-computation hidden states (with local/temporary KV breaking circular dependency, plus blockwise chunk recurrence to trade off recurrent depth and parallel training speed).
- **YOCO (You Only Cache Once):** Yutao Sun, Li Dong, Yi Zhu, Shaohan Huang, Wenhui Wang, Shuming Ma, Quanlu Zhang, Jianyong Wang, and Furu Wei. *You Only Cache Once: Decoder-Decoder Architectures for Language Models.* NeurIPS 2024, [arXiv:2405.05254](https://arxiv.org/abs/2405.05254). Introduces encoding a single global KV cache once from a self-decoder and reusing it across subsequent decoder layers.
- **HySparse & HySparse2:** Yizhao Gao, Jianyu Wei et al., *HySparse: A Hybrid Sparse Attention Architecture with Oracle Token Selection and KV Cache Sharing* ([arXiv:2602.03560](https://arxiv.org/abs/2602.03560)), and Jianyu Wei, Yizhao Gao et al., *HySparse2: Hybrid Sparse Attention with Two-Level KV Sharing* ([arXiv:2609.26368](https://arxiv.org/abs/2609.26368)). Demonstrate two-level KV sharing and YOCO-style bridging between sliding-window local layers and global KV caches.
- **YaRN:** Bowen Peng, Jeffrey Quesnelle, Honglu Fan, and Enrico Shippole. *YaRN: Efficient Context Window Extension of Large Language Models.* ICLR 2024, [arXiv:2309.00071](https://arxiv.org/abs/2309.00071). Provides the frequency-band ramp and attention temperature (`mscale`) formulation used in Section 4.4.

