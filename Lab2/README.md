# Lab2 — Large Language Model Compression

Three parts: implement linear quantization step by step on MobileNetV2 (Part 1), compress the Linear layers of **Qwen3-4B** under four size / quality targets (Part 2), and reproduce a calibration-free MX-format quantization method, AdaptQuant (Part 3).

All PPL numbers are WikiText-2 test perplexity from the provided `eval_ppl_wikitext2()` (2048-token windows, FP16). The FP16 base model has **PPL 13.64**.

---

## Setup

| | |
|:--|:--|
| GPU | NVIDIA RTX A6000 (48 GB) |
| Part 1 | Python 3.11, torch 2.6.0+cu124 |
| Parts 2 and 3 | Python 3.11, torch 2.5.1+cu121, transformers 4.57.6 (5.x needs torch ≥ 2.6) |
| Model | `Qwen/Qwen3-4B`, revision `1cfa9a7` |

---

## Part 1 — Linear quantization ([`part1.ipynb`](part1.ipynb))

| Q | Function | What it does |
|:--:|:--|:--|
| 1 | `linear_quantize` | $q = \text{clamp}(\text{round}(r/S) + Z)$ |
| 2 | `get_quantization_scale_and_zero_point` | asymmetric $S$, $Z$ from min / max |
| 3 | `get_quantization_scale_for_weight` | symmetric per-channel weight scale |
| 4 | `linear_quantize_bias_per_output_channel` | $S_\text{bias} = S_\text{in} S_w$, int32 |
| 5–6 | `quantized_linear`, `quantized_conv2d` | integer-only Linear / Conv |
| 7 | `linear_quantize_weight_per_group` | one scale per group of weights |
| 8 | `search_clipping_range` | MSE-optimal clipping (best ratio 0.7) |
| 9 | `fold_conv_bn` | fold BatchNorm into the convolution |
| 10 | `FakeQuantizeSTE` | fake quantization with a straight-through gradient |

All tests pass. Extra cells after some questions check the results by hand.

---

## Part 2 — Compressing Qwen3-4B ([`Part2/`](Part2))

| Case | Target | Method | Ratio | PPL |
|:--:|:--|:--|--:|--:|
| 1 | > 75%, PPL < 15 | GPTQ, attention 3-bit, MLP 4-bit | **75.66%** | **14.18** |
| 2 | ≥ 81%, PPL < 20 | GPTQ, q/k/v 2-bit, others 3-bit | **81.30%** | **16.67** |
| 3 | SVD ≥ 20%, = 50%, PPL < 50 | activation-aware SVD (21%) + INT8 MLP factors | **50.21%** | **20.02** |
| 4 | pruning ≥ 20%, ≥ 85%, PPL < 50 | structured MLP-neuron pruning (20.45%) + GPTQ 3/2-bit | **85.98%** | **24.63** |

**Compression ratio.** Only the 252 Linear layers of the decoder (3.63 B parameters) count; the original size is 16 bits per weight. Every extra parameter is counted: each group of 128 weights stores an FP16 scale and a $b$-bit zero point ($b + 20/128$ bits per weight at 4-bit), low-rank layers store both factors, and pruned neurons are really removed.

**What mattered.**
- **GPTQ vs. round-to-nearest.** With the same 4-bit format, RTN gives 16.08 and GPTQ 14.02. GPTQ quantizes one column at a time and moves the error onto the columns that are not quantized yet, using $H = 2XX^\top$ from 128 calibration windows of the WikiText-2 *train* split.
- **Layer sensitivity.** Quantizing one layer type to 3-bit at a time shows that `q/k/v_proj` are almost free and the MLP layers (74% of the weights) are the most sensitive, so the mixed-precision cases give the fewest bits to attention.
- **Low rank is the least efficient tool.** Removing 21% of the parameters by (whitened) SVD costs +6.0 PPL, while GPTQ 4-bit saves 74% for +0.38.
- **Structured pruning is cheap but makes quantization harder.** Removing 27.6% of the MLP neurons by $\|W_\text{down}[:,j]\| \cdot \|h_j\|$ costs +2.95 PPL; quantizing the remaining weights then costs more than on the full model.

**Run.**
```bash
cd Part2
bash 314553040_run.sh        # installs packages, runs the 4 cases (about 24 min on an A6000)
```

| File | Content |
|:--|:--|
| `314553040_run.sh` | entry point: install → 4 cases → print ratio and PPL |
| `run_eval.py`, `evaluate.py` | provided evaluation; only the compression call and `compression_rate()` were added |
| `common.py` | target layers, RTN quantization, bit accounting |
| `layerwise.py` | layer-by-layer pass that collects $H$ and compresses each layer |
| `gptq.py`, `svd.py`, `prune.py` | GPTQ, SVD-LLM, structured pruning |
| `case1.py` … `case4.py` | settings of each case |
| `sweep*.py`, `sweep*.sh` | the experiments behind the choices |

---

## Part 3 — Calibration-free MX quantization ([`Part3/`](Part3))

AdaptQuant stores every 16 × 32 tile of every weight and every Linear input activation in **MXFP4** or **MXFP6** (32-value blocks with a power-of-two E8M0 scale). A tile becomes MXFP6 when $\log_2(\text{amax}/\text{rms}) \ge t_1$. The 14 thresholds were derived once on a different model, **Qwen2.5-1.5B**, and are used unchanged on Qwen3-4B, so no Qwen3-4B data is used.

| Setting | Weight bits | Activation bits | Effective | PPL |
|:--|--:|--:|--:|--:|
| uniform MXFP4 / MXFP4 | 4.25 | 4.25 | 4.25 | 18.55 |
| uniform MXFP4 / MXFP6 | 4.25 | 6.25 | 5.25 | 15.30 |
| **AdaptQuant ($b^\star = 5.6$)** | **5.363** | **5.121** | **5.242** | **14.36** |
| uniform MXFP6 / MXFP6 | 6.25 | 6.25 | 6.25 | 13.92 |

The budget is $(W + A)/2 \le 5.3$ bits, including the shared scale and a 1-bit format flag per tile. $b^\star$ was chosen by bits only (the largest one whose realized rate on Qwen3-4B stays within 5.3), not by PPL.

**Run.**
```bash
cd Part3
bash run.sh                  # about 4 min on an A6000
python derive.py --target-bits 5.6 --out thresholds.json   # optional: re-derive the thresholds
```

See [`Part3/README.md`](Part3/README.md) for the bit accounting and the file list.
