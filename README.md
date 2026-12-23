# Efficient LLM Inference

Labs for the Edge AI course at NYCU, Fall 2026.

| Lab | Topic |
|:---:|:------|
| [Lab0](lab0-pytorch-basics) | Fine-tuning MobileNetV2 on CIFAR-10 and speeding up LLM inference with `torch.compile` |
| [Lab1](lab1-cuda-sgemm) | FP32 SGEMM kernel in CUDA, from a naive kernel to 76.5% of cuBLAS |
| [Lab2](lab2-llm-compression) | Compressing Qwen3-4B: linear quantization, GPTQ, low-rank SVD, structured pruning, and MX-format quantization (AdaptQuant) |
| [Lab3](lab3-kv-cache-compression) | KV cache compression: cache-size analysis, KeyDiff / SnapKV / PyramidKV presses in kvpress, RULER evaluation, and a survey of R-KV |
| [Lab4](lab4-speculative-decoding) | Speculative decoding: roofline analysis, draft/target speculation, CUDA graphs and `torch.compile`, tree vs. batched speculation |

## Lab0 — PyTorch Basics and `torch.compile`

All work is in [`Lab0.ipynb`](lab0-pytorch-basics/Lab0.ipynb).

### Part 1: MobileNetV2 on CIFAR-10

Fine-tunes an ImageNet-pretrained MobileNetV2 on CIFAR-10. Images are resized to 224×224, and the classifier head is replaced with a 10-class layer.

| | |
|:--|:--|
| Parameters | 2.24 M |
| MACs | 306 M |
| Optimizer | AdamW (lr `1e-4`, weight decay `1e-4`), batch size 128, 15 epochs |
| Test accuracy | **93.62%** |

The trained weights are saved as [`model.pt`](lab0-pytorch-basics/model.pt) and exported to ONNX as [`model.onnx`](lab0-pytorch-basics/model.onnx) (opset 17). Reloading `model.pt` gives the same accuracy.

### Part 2: Llama 3.2 1B with `torch.compile`

Compares the generation time of `meta-llama/Llama-3.2-1B-Instruct` (FP16, 128 tokens, 10 runs) with and without `torch.compile`, using a static KV cache and `mode="reduce-overhead"`.

| | Median time |
|:--|--:|
| Eager | 1.026 s |
| `torch.compile` | 0.641 s |
| **Speedup** | **1.60×** |

### GPU device query

[`devquery.cu`](lab0-pytorch-basics/devquery.cu) prints the GPU's specs (compute capability, SM count, clocks, memory bus width, L2 cache size).

```bash
nvcc devquery.cu -o devquery
./devquery
```

### Running the notebook

Requires a CUDA GPU. CIFAR-10 is downloaded to `data/cifar10/` on the first run. Part 2 needs access to the [Llama 3.2 model](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) on Hugging Face and a login with `hf auth login`.

## Lab1 — FP32 SGEMM Kernel in CUDA

Writes the same matrix multiplication many times, from a naive kernel to a register-blocked, double-buffered one, using only FP32 CUDA cores. Every step is measured on an RTX A6000 and explained with Nsight Compute metrics.

At $4096^3$:

| Kernel | Time (ms) | GFLOP/s | % of cuBLAS |
|:--|--:|--:|--:|
| cuBLAS (reference) | 5.96 | 23,054 | 100% |
| `naive` | 449.78 | 306 | 1.3% |
| `coalesced` | 63.64 | 2,160 | 9.4% |
| `smem16` | 48.16 | 2,854 | 12.4% |
| `reg2d_128x128x8_8x8` | 10.67 | 12,877 | 55.9% |
| **`custom_vec4_dbuf`** | **7.87** | **17,467** | **76.5%** |

The final kernel is **57× faster than the naive kernel**. Details, profiling and build steps are in [`lab1-cuda-sgemm/README.md`](lab1-cuda-sgemm/README.md).

## Lab2 — Large Language Model Compression

Three parts on model compression. Details and run steps are in [`lab2-llm-compression/README.md`](lab2-llm-compression/README.md).

### Part 1: Linear quantization

Implements linear quantization step by step on MobileNetV2 in [`part1.ipynb`](lab2-llm-compression/part1.ipynb): scale and zero point, per-channel and group-wise quantization, integer-only Linear / Conv, clipping search, BatchNorm folding and fake quantization with a straight-through estimator. All tests pass.

### Part 2: Compressing Qwen3-4B

Compresses the 252 Linear layers of `Qwen/Qwen3-4B` under four targets. PPL is WikiText-2 test perplexity (base model: 13.64).

| Case | Target | Method | Ratio | PPL |
|:--:|:--|:--|--:|--:|
| 1 | > 75%, PPL < 15 | GPTQ, attention 3-bit, MLP 4-bit | 75.66% | 14.18 |
| 2 | ≥ 81%, PPL < 20 | GPTQ, q/k/v 2-bit, others 3-bit | 81.30% | 16.67 |
| 3 | SVD ≥ 20%, = 50%, PPL < 50 | activation-aware SVD + INT8 | 50.21% | 20.02 |
| 4 | pruning ≥ 20%, ≥ 85%, PPL < 50 | structured pruning + GPTQ | 85.98% | 24.63 |

```bash
cd lab2-llm-compression/part2 && bash 314553040_run.sh
```

### Part 3: Calibration-free MX quantization (AdaptQuant)

Every 16 × 32 tile of the weights and activations is stored in MXFP4 or MXFP6, chosen from the tile's $\log_2(\text{amax}/\text{rms})$ with thresholds derived once on a different model (Qwen2.5-1.5B).

| | Effective bits | PPL |
|:--|--:|--:|
| Uniform MXFP4 | 4.25 | 18.55 |
| **AdaptQuant** | **5.242** (limit 5.3) | **14.36** |

```bash
cd lab2-llm-compression/part3 && bash run.sh
```

Parts 2 and 3 need Python 3.11 and `torch==2.5.1+cu121`; the scripts install the other packages from `requirements.txt`.

## Lab3 — KV Cache Compression

Details are in [`lab3-kv-cache-compression/README.md`](lab3-kv-cache-compression/README.md).

### Part 1: KV cache basics

With Llama-3.2-1B, the cache makes generating 64 tokens 12.2× faster at a 4096-token prompt. The cache size $2 \cdot N \cdot L \cdot H_{kv} \cdot d_h \cdot p$ matches the measured size for Llama-3.2-3B (GQA), Gemma-2B (MQA), SmolLM2-1.7B (MHA) and Llama-3.2-1B.

### Part 2: Writing presses for kvpress

Four presses in [`my_presses.py`](lab3-kv-cache-compression/part2/my_presses.py): KeyDiff, keep-first-and-last, SnapKV (window queries recomputed from the hidden states) and PyramidKV. All 35 tests pass. RULER 4K, Llama-3.2-3B-Instruct, half of the cache kept:

| | Full | Knorm | KeyDiff | SnapKV | SnapKV, question-aware |
|:--|--:|--:|--:|--:|--:|
| Average (%) | 92.19 | 72.81 | 86.36 | 62.19 | 84.69 |

### Part 3: Survey

R-KV (NeurIPS 2025), a decoding-time eviction method for reasoning models that combines SnapKV-style attention with a KeyDiff-like redundancy score.

## Lab4 — Speculative Decoding

Draft Qwen2.5-0.5B, target Qwen2.5-3B, all in [`lab4.ipynb`](lab4-speculative-decoding/lab4.ipynb). Details are in [`lab4-speculative-decoding/README.md`](lab4-speculative-decoding/README.md).

- **Roofline:** 676 GB/s and 113.3 TFLOP/s measured (88% / 73% of the datasheet); decoding at batch size 1 sits at 1 FLOP/byte against a ridge point of 168.
- **Speculative decoding:** plain eager speculation is barely faster (math ×1.12), because at batch size 1 the draft's cost follows its layer count, not its size.
- **CUDA graphs + `torch.compile`:** draft step 16.5 → 2.4 ms; speculation then reaches **×2.02** on math (predicted ×2.07).
- **Tree vs. batch:** trees raise τ but only pay off on chat; the batched speedup shrinks from ×1.93 (B = 1) to ×1.48 (B = 16).
