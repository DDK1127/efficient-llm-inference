# Lab4 — Speculative Decoding

Roofline analysis of LLM decoding (Part 1), greedy speculative decoding with a small draft model (Part 2), removing launch overhead with CUDA graphs and `torch.compile` (Part 3), and tree vs. batched speculation (Part 4).

Draft **Qwen2.5-0.5B-Instruct**, target **Qwen2.5-3B-Instruct**, FP16, on an NVIDIA RTX A6000. All work is in [`lab4.ipynb`](lab4.ipynb); all 11 tests pass.

---

## Setup

| | |
|:--|:--|
| Environment | `uv sync` with the TA's `pyproject.toml` / `uv.lock` (Python 3.12, torch 2.14.1+cu126, transformers 5.24.1) |
| Template | [`course-materials/lab4.zip`](../course-materials/lab4.zip) |
| Run | copy `lab4.ipynb` into the TA's lab folder, then `uv run jupyter lab lab4.ipynb` |

---

## Part 1 — Roofline

| | Datasheet | Measured | Fraction |
|:--|--:|--:|--:|
| Bandwidth | 768 GB/s | 676 GB/s | 88.0% |
| FP16 tensor (dense) | 154.8 TFLOP/s | 113.3 TFLOP/s | 73.2% |

Ridge point $I^* = 168$ FLOP/byte. Under a long matmul the GPU hits its 300 W power cap and runs at 1335 MHz instead of the 1800 MHz boost clock. Decoding the target at batch size 1 has $I = 1.0$ FLOP/byte; it needs $B = 247$ to reach the ridge point.

<p>
<img src="figs/roofline_measured.png" width="48%">
<img src="figs/roofline_batch.png" width="48%">
</p>

---

## Part 2 — Speculative decoding

The draft proposes $\gamma = 4$ tokens, the target checks them in one pass, and the matching prefix plus one target token is kept. Output is identical to plain greedy decoding.

| Dataset | τ | Measured | Predicted |
|:--|--:|--:|--:|
| chat | 2.69 | ×0.74 | ×1.64 |
| code | 3.95 | ×1.10 | ×2.41 |
| math | 4.03 | ×1.12 | ×2.46 |

The prediction uses the parameter ratio (c = 0.16), but at batch size 1 the GPU is only 47% busy: the draft's step time follows its layer count (c = 0.67), not its size.

---

## Part 3 — Removing the overhead

| | target | draft |
|:--|--:|--:|
| eager | 24.7 ms | 16.5 ms |
| CUDA graph | 12.9 ms | 4.0 ms |
| `torch.compile` | 12.4 ms | 5.4 ms |
| CUDA graph + compile | 10.6 ms | 2.4 ms |

With CUDA graphs (c = 0.23):

| Dataset | Plain (tok/s) | γ = 2 | γ = 4 |
|:--|--:|--:|--:|
| chat | 93.0 | ×1.48 | ×1.37 |
| code | 92.6 | ×1.65 | ×1.98 |
| math | 92.7 | ×1.73 | **×2.02** (predicted ×2.07) |

---

## Part 4 — Tree vs. batch

- **Tokens to reach the ridge point:** extra tokens of one sequence need 169–185; extra sequences need 247 at C = 320 and never get there from C = 1024, because each sequence brings its own KV cache.
- **Tree speculation** (depth 4, top-k rerank on cumulative log-prob): τ always goes up, but a round costs ~20% more, so only chat gets faster (126.4 → 136.7 tok/s with k = 3).
- **Batched speculation** (left padding, per-row lengths): the speedup shrinks as the batch grows (math: ×1.93 at B = 1, ×1.71 at B = 4, ×1.48 at B = 16), since the verify pass is no longer free.
