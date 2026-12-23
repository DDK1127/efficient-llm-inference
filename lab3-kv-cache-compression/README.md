# Lab3 — KV Cache Compression

Measure the KV cache of a few LLMs (Part 1), write four KV-cache eviction presses for [kvpress](https://github.com/NVIDIA/kvpress) and evaluate them on RULER (Part 2), and survey one compression paper (Part 3).

All runs use **Llama-3.2-3B-Instruct** in float16 unless noted, on an NVIDIA RTX A6000.

---

## Setup

| | |
|:--|:--|
| Environment | `uv sync` in the TA's lab folder (Python 3.11, torch 2.6.0+cu124, transformers 5.2.0, kvpress snapshot `0cb673a`) |
| Template | [`course-materials/lab3.zip`](../course-materials/lab3.zip) |
| This folder | only the files I wrote or produced; copy them into the lab folder to run |

---

## Part 1 — KV cache basics

KV cache bytes $= 2 \cdot N \cdot b \cdot L \cdot H_{kv} \cdot d_h \cdot p$.

**Why cache?** Generating 64 tokens with Llama-3.2-1B:

| Prompt | Cache | No cache | Speedup |
|--:|--:|--:|--:|
| 256 | 0.53 s | 0.78 s | 1.5× |
| 1024 | 0.56 s | 2.04 s | 3.7× |
| 2048 | 0.57 s | 3.76 s | 6.5× |
| 4096 | 0.63 s | 7.75 s | 12.2× |

**Cache size at 1024 tokens** (formula = measured for every model):

| Model | $N$ | $H_q$ / $H_{kv}$ | $d_h$ | Variant | Size |
|:--|--:|:--|--:|:--|--:|
| Llama-3.2-3B | 28 | 24 / 8 | 128 | GQA | 112 MiB |
| Gemma-2B | 18 | 8 / 1 | 256 | MQA | 18 MiB |
| SmolLM2-1.7B | 24 | 32 / 32 | 64 | MHA | 192 MiB |
| Llama-3.2-1B | 16 | 32 / 8 | 64 | GQA | 32 MiB |

<p>
<img src="part1/generation_time.png" width="45%">
<img src="part1/kv_cache_size.png" width="50%">
</p>

---

## Part 2 — Presses in kvpress ([`part2/my_presses.py`](part2/my_presses.py))

| Press | Keeps | Tests |
|:--|:--|:--:|
| `MyKeyDiffPress` | keys whose direction differs most from the mean unit key: $s_i = -\cos(k_i, \bar k)$ | 6 / 6 |
| `KeepFirstLastPress` | the first `n_first` and last `n_last` tokens, as compact tensors | 9 / 9 |
| `MySnapKVPress` | tokens the last 64 context tokens attend to most (window queries recomputed with `q_proj` + RoPE, causal mask, pooling, GQA group mean) | 6 / 6 |
| `MyPyramidKVPress` | SnapKV scores, with a per-layer budget falling linearly from $n_\text{max}$ to $n_\text{min}$ and the same total as SnapKV | 10 / 10 |
| `formula_bytes()` ([`measure_cache.py`](part2/measure_cache.py)) | the Part 1 formula | 4 / 4 |

All 35 tests pass, and the measured cache matches the formula (162.2 / 81.0 / 28.0 MiB for full / KeyDiff 0.5 / KeepFirstLast(4, 252)).

**RULER 4K subset** (64 examples, string match %, `compression_ratio = 0.5`):

| Task | Full | Knorm | KeyDiff | SnapKV | SnapKV (aware) | KeyDiff (aware) |
|:--|--:|--:|--:|--:|--:|--:|
| fwe | 93.75 | 87.50 | 85.42 | 87.50 | 87.50 | 81.25 |
| niah_single_2 | 100.00 | 68.75 | 100.00 | 50.00 | 100.00 | 100.00 |
| qa_1 | 87.50 | 50.00 | 75.00 | 87.50 | 87.50 | 81.25 |
| vt | 87.50 | 85.00 | 85.00 | 23.75 | 63.75 | 83.75 |
| **average** | **92.19** | **72.81** | **86.36** | **62.19** | **84.69** | **86.56** |

- Without the question, SnapKV's window is just the end of the context (filler text), so it drops the needle and the variable chain (niah, vt).
- KeyDiff keeps keys that stand out from the filler, so it holds up without the question.
- With `--query_aware` the question falls inside SnapKV's window: +22.5 points. KeyDiff barely changes (+0.2), because a short question hardly moves the mean key.

Raw outputs are in [`part2/results/`](part2/results).

---

## Part 3 — Paper survey

**R-KV: Redundancy-aware KV Cache Compression for Reasoning Models** (Cai et al., NeurIPS 2025). Decoding-time eviction for reasoning models: each token's score is SnapKV-style attention minus a redundancy term (mean cosine similarity of its key to the others), $Z = \lambda I - (1-\lambda) R$. Within one head the redundancy term ranks tokens almost like KeyDiff. Rated 3 / 5: a useful idea with strong low-budget results, but only one baseline, $\lambda$ tuned on a test set, missing hyperparameters, and headline numbers that do not match its tables.
