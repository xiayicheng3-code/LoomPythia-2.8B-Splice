---
title: LoomPythia-2.8B-Splice
emoji: "\U0001F9EC"
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 5.23.0
app_file: app.py
models:
- YichengXia/LoomPythia-2.8B-Splice
pinned: false
license: apache-2.0
short_description: 16.65x KV-compressed LoomPythia-2.8B with Triton SRAM decode
---

# LoomPythia-2.8B-Splice Live Demo

Interactive ZeroGPU demo for [**LoomPythia-2.8B-Splice**](https://huggingface.co/YichengXia/LoomPythia-2.8B-Splice) (`2.800B` params, **16.65x** global KV compression via Block-Recurrent Unified Tensor Product Attention + fused All-Groups Tensor-Core Triton SRAM decode).

- **Model Weights:** [`YichengXia/LoomPythia-2.8B-Splice`](https://huggingface.co/YichengXia/LoomPythia-2.8B-Splice)
- **Code, Kernels & Technical Report:** [`xiayicheng3-code/LoomPythia-2.8B-Splice`](https://github.com/xiayicheng3-code/LoomPythia-2.8B-Splice)
