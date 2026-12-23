# Lab 4: Speculative Decoding

Everything that is graded is marked in this document. Implementation tasks are in green boxes, report questions are in yellow boxes.

[TOC]

:::danger
**Due: Thursday, December 24, 2026, 23:59**
:::

---

## Overview

When a large language model generates text, every new token needs a full forward pass. At batch size 1, that pass reads every weight of the model from GPU memory but does only one multiply-add per weight. The GPU spends most of its time waiting for memory, and its compute units sit idle.

**Speculative decoding** exploits this. A small *draft* model proposes several tokens ahead, the *draft tokens*, and the large *target* model checks all of them in a single forward pass, which costs about as much as generating one token. The output is exactly the target model's output; only the speed changes.

In this lab you will:

1. build a **roofline model** of your own GPU and use it to predict when a forward pass is memory-bound;
2. implement **speculative decoding** and compare its measured speedup with the prediction of the roofline model;
3. find out where the time actually goes, and remove the overhead with **CUDA graphs** and **`torch.compile`**;
4. decide how to spend the "free" tokens of a memory-bound forward pass: on more candidates for one sequence (**tree speculation**, as in EAGLE-2) or on more sequences (**batching**, as in vLLM).

Everything is built the way inference engines build it: static KV caches, CUDA graphs, compiled models, and prompts from public benchmarks.

| Part | Topic | Points |
|---|---|---:|
| 1 | Roofline and the cost of decoding | 15 |
| 2 | Speculative decoding | 25 |
| 3 | Removing the overhead: CUDA graphs and `torch.compile` | 35 |
| 4 | Where to spend the free tokens: tree vs. batch | 25 |
| | **Total** | **100** |

**Models.** Both models come from the same family and share one tokenizer, which speculative decoding requires.

| | Model | Parameters | Layers | Hidden size | Query / KV heads |
|---|---|---:|---:|---:|---:|
| Draft | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | 0.49 B | 24 | 896 | 14 / 2 |
| Target | [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | 3.09 B | 36 | 2048 | 16 / 2 |

**Prompts.** The first 16 prompts of three public datasets: [MT-Bench](https://huggingface.co/datasets/HuggingFaceH4/mt_bench_prompts) (`chat`, first turn of the writing, roleplay, STEM and humanities questions), [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) (`code`) and [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (`math`). The tests use the first prompt of each dataset, the timings the first three, and the batches of Part 4 the first $B$.

**Symbols.** The lab uses one set of symbols throughout (the notebook has the same table at the top):

| Symbol | Meaning | In the code |
|---|---|---|
| **GPU (Part 1)** | | |
| $F_{\text{peak}}$ | peak compute throughput of the GPU (FLOP/s) | `FP16_TFLOPS` (measured, in TFLOP/s) |
| $\text{Bandwidth}$ | memory bandwidth of the GPU: bytes per second moved to and from DRAM | `BANDWIDTH_GBPS` (measured, in GB/s) |
| $I$ | arithmetic intensity of a kernel: FLOPs per byte moved to and from DRAM | `intensity` |
| $F$ | attainable throughput of a kernel: $\min(F_{\text{peak}},\ I \cdot \text{Bandwidth})$ | |
| $I^{*}$ | ridge point $F_{\text{peak}} / \text{Bandwidth}$ | `I_star` |
| **Models** | | |
| $W$ | number of parameters | `W` |
| $L$ | number of layers | `config.num_hidden_layers` |
| $H_{\text{kv}}$ | number of KV heads per layer | `config.num_key_value_heads` |
| $d_{\text{head}}$ | dimension of one attention head | `config.hidden_size // config.num_attention_heads` |
| $d_{\text{model}}$ | hidden size | `config.hidden_size` |
| $p$ | bytes per value (2 for FP16) | `p` |
| **Workload** | | |
| $B$ | batch size: number of sequences processed together | `B`, `batch` |
| $C$ | tokens already in the KV cache of each sequence (the context) | `C` |
| $T$ | new tokens per sequence in one forward pass | `T`, `n_new` |
| $N$ | new tokens generated for each prompt | `N` |
| **Speculative decoding (Parts 2 to 4)** | | |
| $\gamma$ | draft tokens per round | `gamma` |
| $\tilde{x}_i$ | draft token $i$ of a round ($1 \le i \le \gamma$) | `drafts[:, i - 1]` |
| $a$ | number of draft tokens accepted in one round ($0 \le a \le \gamma$) | `a` |
| $\tau$ | average acceptance length: tokens per round, the average of $a + 1$ (accepted draft tokens + the target's own token) | `tau` |
| $c$ | time of one draft step / time of one target step | `c` |
| $v_\gamma$ | time of one verification pass ($\gamma + 1$ tokens) / time of one target step | `v` |
| $k$, $D$ | children kept per level and depth of a speculation tree (Part 4) | `k`, `depth` |

---

## Setup

### Requirements

- One NVIDIA **T4** GPU (16 GB). The lab is designed for and tested on a T4; all example outputs in this document come from one.
- About 8 GB of free disk space for the model weights.
- Python 3.12, PyTorch 2.14.1, **Transformers 5.24 or newer** and Datasets 5.2, all installed by `uv sync` below. Older Transformers versions are **not** supported: their KV cache API is different.
- No Hugging Face token is needed: the models and datasets are public.

### Running the lab

The lab folder (see [Lab files](#Lab-files) at the end of this document) contains a [uv](https://docs.astral.sh/uv/) environment with pinned versions:

```bash
pip install --user uv          # or: curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync                        # in the lab folder: installs Python 3.12, PyTorch 2.14.1 (CUDA 12.6), Transformers, Datasets
uv run jupyter lab lab4.ipynb
```

Run the cells from top to bottom. The first run downloads about 7 GB of weights and three small datasets.

> The whole notebook takes about 16 minutes on a T4, plus the downloads on the first run. The slowest cells are Question 4.3 (about 6 minutes, including the compilation for batches of several sequences) and the compilation in Question 3.3 (about 4 minutes).

### The notebook

- Only write code between `YOUR CODE STARTS HERE` and `YOUR CODE ENDS HERE`. Do not modify cells marked **(DO NOT MODIFY!!)**.
- Each implementation task has a test. A passing test prints `* Test passed.`
- Tests and timings must be visible in the notebook you submit: **save it with all outputs**.
- Timings vary from run to run. If a number looks wrong, run the cell again, and check that no other process is using the GPU.

---

## Part 1: Roofline and the Cost of Decoding (15 points)

| Question | Task |
|---|---|
| 1.1 | Fill in the official peak numbers of your GPU, then measure what it actually reaches. |
| 1.2 | Implement the formulas for the cost of one decoding step: FLOPs, bytes and arithmetic intensity. |
| 1.3 | Fill in a batch size $B$ that puts a decoding step of the target at the ridge point of 1.1. |

The **roofline model** ([Williams et al., 2009](https://dl.acm.org/doi/10.1145/1498765.1498785)) describes a GPU with two numbers, its peak compute throughput $F_{\text{peak}}$ (FLOP/s) and its DRAM bandwidth $\text{Bandwidth}$ (byte/s), and a kernel with one, its **arithmetic intensity** $I$: the FLOPs it performs divided by the bytes it reads from and writes to DRAM. A kernel needs at least $\mathrm{FLOPs} / F_{\text{peak}}$ seconds to compute and at least $\mathrm{Bytes} / \text{Bandwidth}$ seconds to move its data, so its throughput is at most

$$F = \min\left(F_{\text{peak}},\ I \cdot \text{Bandwidth}\right) \quad \text{FLOP/s}.$$

The two terms are equal at the **ridge point** $I^{*} = F_{\text{peak}} / \text{Bandwidth}$. Below it a kernel is **memory-bound** (its time is set by the bytes), above it **compute-bound** (its time is set by the FLOPs). A decoding step at batch size 1 has $I \approx 1$: 2 FLOPs per weight, and 2 bytes per FP16 weight.

### 1.1 Know your GPU (4 points)

**Task: fill in the official peak numbers of your GPU, then convert two timings into what your GPU actually reaches.** Datasheet numbers are upper bounds; the rest of the lab uses your **measured** numbers: a device-to-device copy for the bandwidth, and a large FP16 matrix multiplication for the compute throughput.

:::success
**Implement** in the notebook (2 points, graded by `test_measure()`):
- `SPEC_BANDWIDTH_GBPS` and `SPEC_FP16_TFLOPS`: the peak DRAM bandwidth and the peak dense FP16 tensor-core throughput from your GPU's datasheet.
- `measure_bandwidth()` and `measure_fp16_tflops()`: convert the measured time into GB/s and TFLOPS.
:::

The test cell draws both rooflines of your GPU in one plot: the datasheet one (dashed) and the measured one (solid), with their peak throughput, bandwidth and ridge point in the legend.

The datasheet peak assumes that the GPU runs at its maximum SM clock. The next cell (given) runs the same matrix multiplication for three seconds and reads the SM clock, the power draw and the reason the clock is limited from `nvidia-smi`:

```text
15 nvidia-smi samples while x @ x (n = 8192) runs at 22.8 TFLOP/s (medians):
    SM clock:   645 MHz (max 1590 MHz)
    power draw: 70 W (limit 70 W)
    clock limited by: SW power cap (0x4)
```

:::warning
**Question 1.1** (2 points)
1. *(1 point)* Report the datasheet and the measured values of the bandwidth and of the FP16 throughput, and what fraction of the datasheet value you measured for each.
2. *(1 point)* From the output of `watch_gpu()`: at which SM clock did the GPU run, compared with its maximum, and what limited the clock (the line "clock limited by")?
:::

### 1.2 KV cache size and the intensity of one decoding step (5 points)

**Task: implement the two formulas below, the KV cache size of one token and the cost of one decoding forward pass.**

**Formula 1: KV cache size.** Every layer stores one key vector and one value vector per KV head for every cached token:

$$\text{KV cache size (bytes)} = 2\,L\,B\,C\,H_{\text{kv}}\,d_{\text{head}}\,p$$

The factor $2$ counts keys and values. Both Qwen models use grouped-query attention (GQA): several query heads share one KV head, so $H_{\text{kv}}$ is smaller than the number of query heads. For one sequence and one cached token ($B = C = 1$) the size is $2\,L\,H_{\text{kv}}\,d_{\text{head}}\,p$.

**Formula 2: one decoding forward pass.** $B$ sequences each add $T$ new tokens on top of $C$ cached tokens. $T$ is 1 for plain decoding (later parts use $T > 1$). Counting only the linear layers and the KV cache reads:

$$\mathrm{FLOPs} = 2\,W\,B\,T$$

$$\mathrm{Bytes} = \underbrace{W\,p}_{\text{weights, read once per pass}} + \underbrace{2\,L\,B\,C\,H_{\text{kv}}\,d_{\text{head}}\,p}_{\text{KV cache: each sequence reads its own once}}$$

The KV term is exactly the KV cache size above. The number of new tokens $T$ does not change it: all new tokens of one sequence read the same cache. The arithmetic intensity is $I = \mathrm{FLOPs} / \mathrm{Bytes}$.

Three factors of 2 appear in Part 1: 2 FLOPs per multiply-add, $2 \times$ `n_bytes` bytes of traffic for a copy of `n_bytes` bytes (read + write), and $p = 2$ bytes per FP16 value.

:::success
**Implement** in the notebook (5 points, graded by `test_kv_bytes_per_token()` and `test_decode_intensity()`):
- `kv_bytes_per_token(config)`: $2\,L\,H_{\text{kv}}\,d_{\text{head}}\,p$ (one sequence, one token). `config` is the configuration object of a Hugging Face model (`target.config` or `draft.config`); the notebook lists the attributes that hold $L$, $H_{\text{kv}}$ and $d_{\text{head}}$.
- `decode_intensity(W, kv_bytes, B, T, C)`: returns the FLOPs, the bytes and $I$ of Formula 2. `W` is the number of parameters, and `kv_bytes` is the result of `kv_bytes_per_token()`.
:::

### 1.3 Where is the balance point? (6 points)

**Task: fill in a batch size $B$ that puts one decoding step of the target at your ridge point $I^{*}$.** The cell uses your `decode_intensity()` with $T = 1$ and $C$ = `MAX_LEN`, and draws your measured roofline with two points: $B = 1$ and your $B$.

:::warning
**Question 1.3** (6 points)
1. *(4 points)* Report your $B$ and include the roofline plot of the cell. Your point should sit near the corner of your roofline; any $B$ within about 10% of the exact value is accepted, so you may also find it by trying a few values.
2. *(2 points)* In one sentence: why does a larger batch raise the arithmetic intensity? (Hint: in Formula 2, which part of the bytes is read only once for the whole batch?)
:::

---

## Part 2: Speculative Decoding (25 points)

One round of speculative decoding:

1. The **draft** proposes $\gamma$ tokens, one at a time: the draft tokens $\tilde{x}_1, \dots, \tilde{x}_\gamma$.
2. The **target** processes the last token and all $\gamma$ draft tokens in **one** forward pass.
3. The draft tokens are accepted up to the first one the target disagrees with. The target's own prediction at that position is added for free.

A round produces between 1 and $\gamma + 1$ tokens for the cost of $\gamma$ draft steps and one target pass.

| Question | Task |
|---|---|
| 2.1 | Implement greedy speculative decoding: the draft proposes $\gamma$ tokens, the target verifies them in one forward pass, and the matching prefix is accepted. |
| 2.2 | Predict the speedup from the roofline of Part 1, then measure it. |

### 2.1 Greedy speculative decoding (18 points)

**Task: complete `spec_decode()`, greedy speculative decoding for one sequence.** With greedy decoding, a draft token is accepted if and only if it equals the target's most likely token. The notebook walks through one round on an example: which model reads which tokens, and which cache slots each step writes.

:::success
**Implement** `spec_decode()` (15 points, graded by `test_spec_decode(spec_decode)`).
Greedy speculative decoding is correct if and only if every output token is the target's top choice given all tokens before it. The test runs the target once over the prompt and your output (the first prompt of each dataset) and checks this at every position. Scoring several tokens in one FP16 pass rounds slightly differently from scoring them one by one, which can flip a near-tie between the two best tokens; after such a flip your text legitimately differs from plain decoding. A token therefore passes if its logit is within 1.0 of the top logit.
:::

:::warning
**Question 2.1** (3 points)
The algorithm is exact, yet the test accepts an output that differs from plain decoding. Explain why in one or two sentences. (Hint: "How the test works" in the notebook.)
:::

### 2.2 Predicted vs. measured speedup (7 points)

**Task: predict the speedup of speculative decoding from the roofline of Part 1, then measure it.** Every cost is measured relative to one plain target step (one forward pass with one new token): $c$ = time of one draft step / time of one target step, and $v_\gamma$ = time of one target pass with $\gamma + 1$ new tokens / time of one target step. One round takes $\gamma$ draft steps and one verification pass, that is $\gamma c + v_\gamma$ target steps, and produces $\tau$ tokens on average, while plain decoding produces 1 token per target step:

$$\text{speedup} = \frac{\tau}{\gamma\,c + v_\gamma}.$$

> **Same formula as in the lecture, different symbols.** The lecture slides use the formula of SubSpec ([Wang et al., 2025](https://arxiv.org/abs/2509.18344)): one round takes $\mathcal{D} \cdot t_{\text{Draft}} + \gamma \cdot t_{\text{Target}}$, so $\text{speedup} = \tau \,/\, \big(\mathcal{D} \cdot t_{\text{Draft}} / t_{\text{Target}} + \gamma\big)$. There, $\mathcal{D}$ is the draft depth and $\gamma \cdot t_{\text{Target}}$ is the time of the parallel verification pass (typically 1 to 2 target passes). In this lab: the slides' $\mathcal{D}$ is our $\gamma$ (draft tokens per round; for the tree of Part 4 it is our depth $D$), $t_{\text{Draft}} / t_{\text{Target}}$ is our $c$, the slides' $\gamma$ is our $v_\gamma$, and $\tau$ is the same. In this lab, $\gamma$ always means the number of draft tokens per round, as in Leviathan et al. and in the code (`gamma`).

:::success
**Implement** in the notebook (2 points, graded on the output): the ideal values of `c` and `v` from Part 1, and the predicted speedup. A decoding step at batch size 1 is memory-bound, so its time is $\mathrm{Bytes} / \text{Bandwidth}$, and $c$ and $v_\gamma$ are ratios of bytes: compute them with your `decode_intensity()`.
:::

Example output format (one run; your numbers will differ):

```text
ideal costs: c = 0.16, v_4 = 1.00

[code] plain  26.0 tok/s | speculative  27.4 tok/s | tau 3.95 | speedup: measured x1.05, predicted x2.41
```

:::warning
**Question 2.2** (5 points)
1. *(2 points)* Report $\tau$, the measured and the predicted speedup for the three datasets in one table.
2. *(2 points)* Which dataset reaches the highest $\tau$, and which the lowest? Give one reason in one or two sentences. (Hint: how predictable is the text of each dataset?)
3. *(1 point)* Is the measured speedup higher or lower than the prediction? (Question 3.1 finds out why.)
:::

---

## Part 3: Removing the Overhead: CUDA Graphs and `torch.compile` (35 points)

In Question 2.2 the measured speedup stayed far below the prediction. Question 3.1 finds out where the time goes; Questions 3.2 to 3.4 remove the overhead.

Two tools address two different sources of overhead:

| | What it removes | How |
|---|---|---|
| **CUDA graph** | CPU time to launch hundreds of small kernels | Records all kernel launches of one forward pass once, then replays them with one call |
| **`torch.compile`** | GPU time and memory traffic of many small kernels | Fuses element-wise operations (for example, the kernels of one RMSNorm) into one generated kernel |

Both need fixed shapes, and CUDA graphs also need fixed memory addresses: the static caches of Part 2 provide both.

### 3.1 Where does the time go? (10 points)

**Task: no new code. Use a profile to find out why the measured speedup of Question 2.2 stays far below the prediction.** The notebook measures the real $c$ and compares it with the parameter ratio and the layer ratio of the two models, then profiles one call of `spec_decode()` with `torch.profiler` (built into PyTorch): wall-clock time, time the GPU spent running kernels, number of kernel launches, and the most expensive kernels.

:::warning
**Question 3.1** (10 points)
1. *(3 points)* Report the wall time, the GPU busy time and their ratio, and the number of kernel launches per generated token (the profiled call generates 64 tokens).
2. *(4 points)* Report your measured $c$, the parameter ratio and the layer ratio. Which ratio is $c$ closer to? Explain in one or two sentences. (Hint: at batch size 1 the GPU waits for the CPU to launch kernels, and every layer launches the same kernels.)
3. *(3 points)* Based on your answer to 2: to make a draft model fast, is it more important to have fewer parameters or fewer layers? One sentence. (The draft of [EAGLE](https://arxiv.org/abs/2401.15077) has a single decoder layer.)
:::

### 3.2 CUDA graphs (10 points)

**Task: complete `GraphStep`, which records one forward pass as a CUDA graph and runs every later step as a replay.** A graph replays exactly the recorded kernels on exactly the recorded memory, so a `GraphStep` serves one fixed number of new tokens, reads its inputs from static buffers, and works on a static KV cache. It warms up on a side stream (memory allocation and lazy initialisation must not happen inside a graph), records one pass inside `torch.cuda.graph(...)`, and at run time copies the new inputs into its static buffers and replays.

:::success
**Implement** `GraphStep` (7 points, graded by `test_graph_step()`).
The test requires exactly the same predictions as a normal forward pass. See [CUDA Graphs](https://pytorch.org/docs/stable/notes/cuda.html#cuda-graphs) in the PyTorch documentation (whole-network capture).
:::

:::warning
**Question 3.2** (3 points)
1. *(1 point)* Report the output of `measure('no compile')`.
2. *(2 points)* Which model saves a larger fraction of its step time with a CUDA graph, the target or the draft? Explain in one sentence with your answer to Question 3.1.
:::

### 3.3 `torch.compile` (5 points)

**Task: complete `compile_model()`, which compiles the decoder of a model in place, then compare CUDA graphs and compilation.** Compile only the decoder `model.model`: the LM head is one large matrix multiplication with nothing to fuse. Together with compilation, the notebook switches both models to a given attention function, `gqa_attention()`, which reads each KV head once for the query heads that share it instead of copying it, as inference engines do. All later parts use the compiled models, and their CUDA graphs record the compiled kernels.

Attention reads all `MAX_LEN` slots of a static cache in every step, including the unused ones. Inference engines avoid this cost with attention kernels that take the actual length of every sequence as an input (paged attention in vLLM, FlashDecoding), so that a CUDA graph of a fixed shape still reads only the cached tokens.

:::success
**Implement** `compile_model(model)` (2 points, graded on the output): compile `model.model` with `module.compile()`.
:::

:::warning
**Question 3.3** (3 points)
1. *(1 point)* Report the compile time, and the step time of each model in the four combinations (normal / CUDA graph × with / without `torch.compile`), from the outputs of `measure('no compile')` and `measure('compile')`.
2. *(1 point)* Which combination is the fastest for the target, and which for the draft?
3. *(1 point)* In one sentence each: what does a CUDA graph remove, and what does `torch.compile` remove? (Hint: the table at the beginning of Part 3.)
:::

### 3.4 Speculative decoding with CUDA graphs (10 points)

**Task: complete `spec_graph()`, the same algorithm as `spec_decode()` of Question 2.1, with every forward pass replayed as a CUDA graph.** The draft has two graphs, for one and for two new tokens: it reads its one or two unseen tokens in one replay. The draft is memory-bound, so two tokens cost about as much as one.

:::success
**Implement** `spec_graph()` (6 points, graded by `test_spec_decode(spec_graph)`).
:::

:::warning
**Question 3.4** (4 points)
1. *(1 point)* Report the speed of plain decoding and speculative decoding ($\gamma$ = 2 and 4) with CUDA graphs, for the three datasets.
2. *(2 points)* For one dataset and $\gamma = 4$: plug the $c$ and $v_4$ printed by the cell and your $\tau$ into the formula of 2.2. Is this prediction closer to the measured speedup than the prediction of Question 2.2?
3. *(1 point)* In one sentence: why do we compare with plain decoding **with** CUDA graphs here, and not with the plain decoding of Part 2?
:::

---

## Part 4: Where to Spend the Free Tokens: Tree vs. Batch (25 points)

A memory-bound forward pass can process extra tokens almost for free. There are two ways to spend them:

| | More candidates (tree speculation) | More sequences (batching) |
|---|---|---|
| Weight reads | once per pass, shared | once per pass, shared |
| KV cache reads | one shared cache | one cache per sequence, grows with the batch |
| Is every extra token useful? | no, only the accepted path | yes, it belongs to another request |
| Improves | latency of one sequence | throughput |

Everything in this part uses the compiled models, static caches and CUDA graphs. Both options need their own attention mask and position ids; the graphs of `GraphStep(..., custom_mask=True)` read them from static buffers.

### 4.1 How many extra tokens are free? (5 points)

**Task: with your `decode_intensity()`, find how many tokens one forward pass of the target can take before it reaches your ridge point $I^{*}$, in the two ways of Part 4: more tokens per sequence ($B = 1$, growing $T$, as in the tree of 4.2) or more sequences ($T = 1$, growing $B$, as in the batch of 4.3).** The notebook prints both numbers for context lengths $C$ from `MAX_LEN` to 16384.

:::success
**Implement** `tokens_to_ridge(C, vary)` (2 points, graded on the output).
:::

:::warning
**Question 4.1** (3 points)
1. *(1 point)* Include the table.
2. *(1 point)* How do the two numbers change as $C$ grows?
3. *(1 point)* In one sentence: why do extra sequences stop being free at long contexts, while extra tokens of one sequence stay almost free? (Hint: in Formula 2, the KV cache bytes grow with $B$ but not with $T$.)
:::

### 4.2 Tree speculative decoding (10 points)

**Task: complete `rerank()` and `accept_path()`, the two decisions of tree speculation (which nodes the tree keeps, and which path the target accepts), then compare chain and tree speculation.** A chain of draft tokens fails at its first wrong token, yet when the draft's top choice is wrong, its second or third choice is often right. The tree of this lab is built level by level, as in the expansion step of EAGLE-2 ([Li et al., 2024](https://arxiv.org/abs/2406.16858)); EAGLE-2 then reranks all candidates and verifies only the best ones, whereas this lab, like SubSpec, verifies every kept node: the $k$ most likely next tokens of the root (the last token of the sequence) form depth 1; then the $k$ nodes of depth $j$ are fed to the draft in **one** pass, every node proposes its top-$k$ children, and the $k$ children with the highest **cumulative** log-probability (summed along the path from the root) form depth $j + 1$. With depth $D$ the tree always has $1 + kD$ nodes, so every pass is a CUDA graph with a fixed shape, and the draft runs $D$ passes per round, as many as a chain with $\gamma = D$. For example, $k = 2$, $D = 3$:

```
depth:      0        1        2        3
                ┌── [1] ─┬── [3] ──── [5]
           [0] ─┤        └── [4] ──── [6]
                └── [2]
parents = [-1, 0, 0, 1, 1, 3, 4]
```

The given code handles the **tree attention mask** (each node attends to the cached prefix, its ancestors and itself), the **position ids by depth**, and the **KV compaction** (the accepted nodes are moved next to the root, in place). The target verifies all nodes in one pass; starting at the root, the accepted path always continues with the child whose token is the target's choice, until no child matches.

:::success
**Implement** in the notebook (5 points):
- `rerank(score, child_lp, child_tok, k)`: keep the $k$ best of the $k^2$ children (2 points, graded by `test_rerank()`).
- `accept_path(parents, tokens, best)`: the accepted path (3 points, graded by `test_accept_path()` and `test_spec_decode(spec_tree, 3, 4)`, the same greedy check as in Parts 2 and 3).
:::

:::warning
**Question 4.2** (5 points)
The notebook compares chain speculation ($\gamma = 4$) with trees of the same depth ($D = 4$, $k = 2$ and $3$): the same number of draft passes, but 5, 9 and 13 tokens per verification pass.
1. *(2 points)* Report $\tau$ and the speed for the three datasets in one table.
2. *(2 points)* Does the tree reach a higher $\tau$ than the chain? Is it also always faster? Answer in one or two sentences. (Hint: a tree verifies 9 or 13 tokens per pass instead of 5.)
3. *(1 point)* For which dataset does the tree raise $\tau$ the most?
:::

### 4.3 Batched speculative decoding (10 points)

**Task: complete `make_batch()` and two steps of `BatchDecoder.spec()`, then compare plain and speculative decoding for $B$ = 1, 4 and 16.** Serving systems process many requests at once. With batching, the extra tokens of a forward pass come from other sequences: every one of them is useful, but every sequence reads its own KV cache.

**Building a batch.** `make_batch()` pads every prompt on the **left** to the length of the longest prompt of the batch, so that all rows end at the same column. Padding tokens are masked out, and the positions of a row start after them.

**Every row keeps its own length (given).** The rows of a batch accept different numbers of draft tokens in a round. Serving systems such as vLLM give every sequence its own cache slots, so that no accepted draft token is thrown away. `BatchDecoder` does the same with static caches: row $b$ holds its tokens in slots `pad_b .. len_b - 1`; a pass writes the new tokens of all rows at the same slots after the longest row; every row attends only to its own slots and new tokens, through its own attention mask and position ids; and after verification every row moves its accepted tokens to `len_b, len_b + 1, ...`. The masks and these moves run inside CUDA graphs with fixed shapes, so a round synchronizes with the CPU only once.

:::success
**Implement** in the notebook (5 points):
- `make_batch(texts)` (2 points, graded by `test_make_batch()`).
- The two steps of `BatchDecoder.spec()` marked `YOUR CODE`: the accepted draft tokens and next token of every row, and the new lengths (3 points, graded by `test_spec_batch()`, the greedy check for every row of a batch of 4).
:::

:::warning
**Question 4.3** (5 points)
1. *(2 points)* Report plain and speculative throughput (tokens per second over all rows), the speedup, and $\tau$ for $B$ = 1, 4 and 16 and the three datasets, in one table.
2. *(2 points)* Does the speedup of speculative decoding grow or shrink as $B$ grows? Explain in one or two sentences. (Hint: Question 4.1. A larger batch brings the pass closer to the ridge point, so the extra draft tokens are no longer free.)
3. *(1 point)* For one dataset, report $\tau$ and the $\tau$ "if all rows took the minimum" printed by the notebook. Which is larger?
:::

---

## Report

- One PDF file, `report.pdf`, in English or Traditional Chinese.
- Answer every question in a yellow box, in order, with the question number.
- **At most 150 words per answer**. Tables and plots do not count. Most questions ask you to copy numbers from your notebook into a table; a question that asks *why* needs only one or two sentences.
- **Every claim must be supported by a number, table or plot from your own notebook output.** Answers that only restate general knowledge receive no credit.
- You may use AI tools. You are graded on whether your answers are correct and supported by your own measurements.

---

## Submission

Submit one zip file named `Lab4_<student_id>.zip` that contains exactly two files, with no folder around them:

```text
Lab4_<student_id>.zip
├── <student_id>.ipynb    # your lab4.ipynb, renamed; run from top to bottom and saved WITH all outputs
└── report.pdf
```

For example, a student with ID `12345678` submits `Lab4_12345678.zip` containing `12345678.ipynb` and `report.pdf`. Do not include `.venv/`, the model weights or any other file.

---

## Grading summary

| Part | Item | Graded by | Points |
|---|---|---|---:|
| 1 | 1.1 measurement functions | `test_measure()` | 2 |
| | Question 1.1 | report | 2 |
| | 1.2 `kv_bytes_per_token()`, `decode_intensity()` | tests | 5 |
| | Question 1.3 | report | 6 |
| 2 | 2.1 `spec_decode()` | `test_spec_decode()` | 15 |
| | Question 2.1 | report | 3 |
| | 2.2 ideal costs and predicted speedup | output | 2 |
| | Question 2.2 | report | 5 |
| 3 | Question 3.1 | report | 10 |
| | 3.2 `GraphStep` | `test_graph_step()` | 7 |
| | Question 3.2 | report | 3 |
| | 3.3 `compile_model()` | output | 2 |
| | Question 3.3 | report | 3 |
| | 3.4 `spec_graph()` | `test_spec_decode()` | 6 |
| | Question 3.4 | report | 4 |
| 4 | 4.1 `tokens_to_ridge()` | output | 2 |
| | Question 4.1 | report | 3 |
| | 4.2 `rerank()` | `test_rerank()` | 2 |
| | 4.2 `accept_path()` | `test_accept_path()`, `test_spec_decode(spec_tree)` | 3 |
| | Question 4.2 | report | 5 |
| | 4.3 `make_batch()` | `test_make_batch()` | 2 |
| | 4.3 `BatchDecoder.spec()` | `test_spec_batch()` | 3 |
| | Question 4.3 | report | 5 |
| | | **Total** | **100** |

A test only counts if it passes in the outputs of the notebook you submit.

---

## Penalty

- **Late submission:** −10% of the total score for each day late.
- **Wrong file name or zip structure:** −5 points.
- **Notebook submitted without outputs:** 0 points for all implementation items.

---

## References

- Y. Leviathan, M. Kalman, Y. Matias. [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192). ICML 2023.
- C. Chen et al. [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318). 2023.
- P.-S. Wang et al. [Speculate Deep and Accurate: Lossless and Training-Free Acceleration for Offloaded LLMs via Substitute Speculative Decoding](https://arxiv.org/abs/2509.18344) (SubSpec). NeurIPS 2025.
- X. Miao et al. [SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification](https://arxiv.org/abs/2305.09781). ASPLOS 2024.
- S. Williams, A. Waterman, D. Patterson. [Roofline: An Insightful Visual Performance Model for Multicore Architectures](https://dl.acm.org/doi/10.1145/1498765.1498785). CACM 2009.
- Y. Li, F. Wei, C. Zhang, H. Zhang. [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](https://arxiv.org/abs/2406.16858). EMNLP 2024.
- W. Kwon et al. [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) (vLLM). SOSP 2023.
- PyTorch documentation: [CUDA Graphs](https://pytorch.org/docs/stable/notes/cuda.html#cuda-graphs), [`torch.compile`](https://pytorch.org/docs/stable/generated/torch.compile.html).
- Optional: T. Cai et al. [Medusa](https://arxiv.org/abs/2401.10774). ICML 2024. Y. Li et al. [EAGLE](https://arxiv.org/abs/2401.15077). ICML 2024.

---

## Lab files

The lab is distributed as one zip file. Unzip it, then run `uv sync` and `uv run jupyter lab lab4.ipynb` inside the folder (see [Running the lab](#Running-the-lab)).

```text
lab4/
├── lab4.ipynb         # the notebook: complete the YOUR CODE blocks, run it from top to bottom
├── pyproject.toml     # Python environment for uv (do not modify)
├── uv.lock            # exact version of every package (do not modify)
└── .python-version    # Python version used by uv; a hidden file (do not modify)
```

`uv sync` creates `.venv/` (the Python environment) in this folder. The model weights and datasets are downloaded to the Hugging Face cache (`~/.cache/huggingface`), not to this folder. Neither is part of your submission.
