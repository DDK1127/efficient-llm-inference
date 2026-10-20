# Lab1 — FP32 SGEMM Kernel in CUDA

This lab writes the same matrix multiplication many times, from a naive kernel to a register-blocked, double-buffered kernel. Every step was measured, and every speedup (or slowdown) is explained with Nsight Compute (`ncu`) metrics.

$$C = \alpha \, A B + \beta \, C \qquad A: M \times K,\ B: K \times N,\ C: M \times N \quad \text{(row-major, FP32)}$$

**Result:** the final kernel is **57× faster than the naive kernel** and reaches **76.5% of cuBLAS** at $4096^3$, using only FP32 CUDA cores.

---

## Contents

1. [Setup](#setup)
2. [Summary of results](#summary-of-results)
3. [The optimization journey](#the-optimization-journey)
   - [Part 0 — know the hardware limits](#part-0--know-the-hardware-limits)
   - [Part 1 — naive kernel](#part-1--naive-kernel)
   - [Part 2 — coalescing](#part-2--coalescing)
   - [Part 3a — shared-memory tiling](#part-3a--shared-memory-tiling)
   - [Part 3b — 2D register blocking](#part-3b--2d-register-blocking)
   - [Part 4 — vectorized loads and double buffering](#part-4--vectorized-loads-and-double-buffering)
4. [What I learned](#what-i-learned)
5. [Files](#files)
6. [Build and run](#build-and-run)

---

## Setup

| | |
|:--|:--|
| GPU | NVIDIA RTX A6000 (GA102, sm_86), 84 SMs, 48 GB GDDR6 |
| Toolkit | CUDA 12.4, `nvcc -O3 -use_fast_math`, Nsight Compute 2025.4 |
| Benchmark | `./sgemm`: median of 20 launches, L2 flushed before each launch |
| Profiling | `scripts/profile.sh <kernel> 2048 2048 2048` (`ncu --set full --clock-control none`) |
| Rules | FP32 CUDA cores only (no tensor cores / TF32 / WMMA / `mma.sync`), no libraries inside kernels |

---

## Summary of results

`./sgemm all 4096 4096 4096`:

| Kernel | Time (ms) | GFLOP/s | % of cuBLAS | % of peak FP32 | vs. naive |
|:--|--:|--:|--:|--:|--:|
| cuBLAS (reference) | 5.96 | 23,054 | 100% | 59.6% | |
| `naive` | 449.78 | 306 | 1.3% | 0.8% | 1× |
| `coalesced` | 63.64 | 2,160 | 9.4% | 5.6% | 7.1× |
| `smem16` | 48.16 | 2,854 | 12.4% | 7.4% | 9.3× |
| `smem32` | 49.18 | 2,795 | 12.1% | 7.2% | 9.1× |
| `reg2d_128x128x8_8x8` | 10.67 | 12,877 | 55.9% | 33.3% | 42× |
| `reg2d_128x128x16_8x8` | 10.38 | 13,245 | 57.5% | 34.2% | 43× |
| `custom_vec4` | 9.33 | 14,736 | 64.6% | 38.1% | 48× |
| **`custom_vec4_dbuf`** | **7.87** | **17,467** | **76.5%** | **45.1%** | **57×** |

`scripts/grade.sh` ([`grade_final.txt`](grade_final.txt)): all correctness and compute-sanitizer checks pass, all six reg2d configs are correct, and Part 4 scores **10 / 10**.

### One table for the whole story

Each step fixes the bottleneck found by the previous step and exposes a new one:

| Step | Main bottleneck (ncu) | What I changed | Key metric | Speedup |
|:--|:--|:--|:--|--:|
| naive | L1 handles scattered sectors (*LG Throttle* 94%) | — | 16.5 sectors / request | |
| coalesced | too many global load instructions (LSU 92%) | `threadIdx.x → col` | 16.5 → **2.5** sectors / request | 7.1× |
| smem | too many shared load instructions (*MIO Throttle*) | tile into shared memory | global loads ÷ TILE, but 1.25 LDS / FMA | 1.3× |
| reg2d | low occupancy, waiting on global loads | 8×8 outer product in registers | 1.25 → **0.0625** LDS / FMA | 4.5× |
| vec4 | waiting on global loads (*Long Scoreboard*) | `float4` tile loads | instructions −13% | 1.13× |
| dbuf | *Short Scoreboard* (B-fragment bank conflict) | double buffering | cycles / instruction −26% | 1.19× |

---

## The optimization journey

### Part 0 — know the hardware limits

$$\text{Peak FP32} = 2 \times 10{,}752\ \text{cores} \times 1.80\ \text{GHz} = 38{,}707\ \text{GFLOP/s}$$
$$\text{Peak DRAM BW} = 16\ \text{Gbps} \times 384\ \text{bit} / 8 = 768\ \text{GB/s}$$

- Ridge point: $38{,}707 / 768 \approx 50.4$ FLOP/byte.
- SGEMM at $4096^3$ (read $A$, $B$ once, write $C$ once): $\text{AI} = 4096 / 6 \approx 683$ FLOP/byte.
- $683 \gg 50.4$, so SGEMM **should be compute-bound**. Any kernel far below the FP32 peak is not using its data well enough.

### Part 1 — naive kernel

**Code:** one thread per output element, `threadIdx.x → row` (given, not modified).

**Observation (ncu, $2048^3$):**

| Metric | Value |
|:--|--:|
| Memory throughput / Compute throughput | 98.5% / 11.9% |
| L1 / L2 / DRAM throughput | 99.0% / 1.6% / 2.0% |
| Global load sectors per request | **16.50** (ideal: 4) |
| Top stall | *LG Throttle*: 180.6 of 192.1 cycles per instruction (94%) |
| FMA pipe | 0.85% |
| GFLOP/s | 305 (**0.79%** of peak) |

**Why:** a warp is 32 consecutive *rows* of the same column.
- Reading `A[row][k]`: 32 addresses that are $4K$ bytes apart → 32 sectors.
- Reading `B[k][col]`: all threads read the same address → 1 sector.
- Average $(32+1)/2 = 16.5$, exactly the measured value.

The L1 hit rate is 99%, so DRAM is almost idle. The problem is that L1 has to process many scattered sectors per request, and the load queue is always full.

### Part 2 — coalescing

**Change:** only the thread mapping. `threadIdx.x → col`, and the grid x/y are swapped. Same algorithm, same loads, same order.

**Before vs. after (ncu, $2048^3$):**

| Metric | naive | coalesced | Change |
|:--|--:|--:|:--|
| Global load requests | 537,001,984 | 537,001,984 | **same** |
| Global load sectors | 8.86 G | 1.34 G | −84.85% |
| Sectors per request | 16.50 | **2.50** | |
| L1 *Mem Busy* | 98.5% | 46.0% | |
| DRAM read | 868 MB | 868 MB | **same** |
| LSU pipe / FMA pipe | 12% / 0.85% | 92% / 6.5% | |
| Time | 59.5 ms | 7.74 ms | **7.7×** |

**Why:** now a warp is 32 consecutive *columns* of one row. Reading `A` is a broadcast (1 sector) and reading `B` is 128 contiguous bytes (4 sectors): $(1+4)/2 = 2.5$. The number of requests and the DRAM traffic do not change, so the speedup comes only from less work inside L1.

**New bottleneck:** every FMA still needs **2 global load instructions**. L1 accepts only about 0.5 load requests per cycle per SM, so the FMA pipe is capped at about $0.5 / 2 / 4 \approx 6.25\%$ (measured 6.55%). To go faster, each load must feed more FMAs.

### Part 3a — shared-memory tiling

**Change:** each block loads one TILE×TILE tile of $A$ and $B$ into shared memory, synchronizes, and every thread then does TILE FMAs from shared memory. Out-of-range elements are filled with 0, so any $M, N, K$ works.

**Result:** global loads per FMA drop from 2 to $2/\text{TILE}$, but the kernel is only **1.3×** faster.

| Metric | coalesced | smem16 | smem32 |
|:--|--:|--:|--:|
| Global load requests | 537.0 M | 33.7 M | 16.9 M |
| Shared load instructions per FMA | 0 | **1.25** | **1.25** |
| Top stall | *LG Throttle* 17.3 | *MIO Throttle* 14.1 | *MIO Throttle* 20.1 |
| Occupancy | 66.7% | 100% | 66.7% |
| Time at $2048^3$ (ms) | 7.85 | **5.95** | 6.23 |

**Why only 1.3×:** each FMA still reads 2 floats (`As[ty][k]` and `Bs[k][tx]`) from shared memory. The compiler merges four `As` reads into one `LDS.128`, giving $1 + 1/4 = 1.25$ load instructions per FMA. The bottleneck just moved from global load instructions to shared load instructions (the MIO queue).

**Why smem32 is slower than smem16:** the number of shared loads per FMA does not depend on TILE. But a 1024-thread block fits only once per SM on sm_86 (max 1536 threads), so occupancy drops to 66.7%. Both kernels wait ~35.5 cycles per instruction, and with fewer warps smem32 issues fewer instructions per cycle:

$$\text{issue rate} \approx \frac{\text{warps per scheduler}}{\text{cycles per instruction}}:\quad \frac{11.9}{35.7} = 0.33\ \ \text{vs.}\ \ \frac{8.0}{35.5} = 0.23$$

This predicts smem32 to be 1.11× slower; ncu measured 1.12×.

### Part 3b — 2D register blocking

**Change:** each thread computes a $T_M \times T_N$ block of $C$ in registers. For each $k$ it loads $T_M$ values of $A$ and $T_N$ values of $B$ into registers and does $T_M T_N$ FMAs (an outer product). $A$ is stored transposed in shared memory (`As[k][m]`).

$$\frac{\text{shared-memory floats}}{\text{FMA}} = \frac{T_M + T_N}{T_M T_N}: \qquad 8{\times}8 \to 0.25, \quad 8{\times}4 \to 0.375, \quad 4{\times}4 \to 0.5$$

With 8×8 a thread loads 16 floats (4 × `LDS.128`) and does 64 FMAs: **0.0625 load instructions per FMA, 20× fewer than 3a**.

**Six configurations** (`BM x BN x BK _ TM x TN`; ncu at $2048^3$, GFLOP/s at $4096^3$):

| Config | GFLOP/s | Regs | Smem | Occupancy (theo. / achieved) | Top stall | Bank conflicts LD / ST |
|:--|--:|--:|--:|:--:|:--|--:|
| 128x128x16_8x8 | **13,245** | 112 | 16 KB | 33% / 27% | Long Scoreboard 1.29 | 33.6M / 31.5M |
| 128x128x8_8x8 | 12,877 | 114 | 8 KB | 33% / 27% | Long Scoreboard 1.19 | 33.6M / 14.7M |
| 128x64x8_8x4 | 11,300 | 80 | 6 KB | 50% / 46% | Long Scoreboard 2.80 | 0 / 29.4M |
| 256x128x8_8x8 | 10,614 | 114 | 12 KB | 33% / 33% | Long Scoreboard 2.47 | 33.6M / 15.3M |
| 128x128x8_4x4 | 9,491 | 64 | 8 KB | 67% / 67% | Long Scoreboard 5.38 | 0 / 15.4M |
| 64x64x8_4x4 | 8,938 | 60 | 4 KB | 67% / 64% | Long Scoreboard 6.82 | 0 / 29.4M |

**Observations:**

1. **Register blocking is the biggest jump** (4.5× over smem16). The *MIO Throttle* stall drops from 14.1 to 0.23 cycles, and the FMA pipe goes from 12% to 36%.
2. **The ranking follows $(T_M+T_N)/(T_M T_N)$**: 8×8 > 8×4 > 4×4. The 4×4 configs have 2.5× higher occupancy but are still the slowest — fewer loads per FMA matters more than more warps.
3. **Low occupancy is fine here.** 64 accumulators per thread need >110 registers, so only 2 blocks fit per SM (27% occupancy). But each instruction now waits only 6.3 cycles (35 cycles in 3a), so ~3 warps per scheduler are enough.
4. **A bigger tile can be slower.** `256x128x8_8x8` is 18–25% slower than `128x128x8_8x8`:
   - Only 1 block fits per SM. At $2048^3$ there are 128 blocks for 84 SMs, so 40 SMs run one block and then sit idle (`sm__cycles_active` min 1.67M vs. max 3.34M cycles). ncu reports a *Tail Effect*.
   - With one block per SM, all 16 warps hit `__syncthreads()` together and then issue global loads together. *Barrier* goes 0.46 → 0.70 and *Long Scoreboard* 1.19 → 2.47 cycles; cycles per instruction go 6.3 → 8.8.
5. **Bank conflicts, explained exactly.** The transposed store `As[k][m]` puts one warp on only 4 banks (8-way conflict; 16-way with $B_K = 16$). Reading the 8-wide `B` fragment has a 32-byte stride (2-way conflict). The predicted wavefront counts match ncu for 5 of 6 configs. Neither is the main stall at this stage.

### Part 4 — vectorized loads and double buffering

Graded chain (each step adds **one** optimization; timed by `grade.sh` at $4096^3$, best of 3 × median of 20):

```cpp
kPart4Chain = { "reg2d_128x128x8_8x8", "custom_vec4", "custom_vec4_dbuf" };
```

| Step | Kernel | Time (ms) | Speedup | Points |
|:--:|:--|--:|--:|--:|
| 0 | `reg2d_128x128x8_8x8` | 10.754 | — | start |
| 1 | `custom_vec4` | 9.478 | **1.135×** | 5 |
| 2 | `custom_vec4_dbuf` | 7.944 | **1.193×** | 5 |

The base kernel was chosen over the faster `128x128x16_8x8` because it is simpler and avoids the 16-way store conflict of $B_K = 16$.

#### Step 1: `float4` global loads

**Observation:** in the base kernel each thread loads the tiles one float at a time (8 `LDG` per thread per K step), and *Long Scoreboard* (waiting for global loads) is the top stall.

**Change:** load the $A$ and $B$ tiles with `float4` (`LDG.E.128`), and store the $B$ tile with `STS.128`. The compute loop is unchanged.

| Metric (ncu, $2048^3$) | base | vec4 | Change |
|:--|--:|--:|:--|
| Global load requests | 4.33 M | 1.18 M | −72.7% |
| Executed instructions | 399 M | 347 M | −13.1% |
| Shared store bank conflicts | 14.68 M | 2.10 M | −85.7% (8-way → 2-way) |
| FMA pipe | 36.1% | 44.6% | |

**Why it works:** the FFMA count is the same, but fewer instructions are needed to move data — including the integer address math (`LEA`, `IADD3`, `SHF`), because 4 floats share one address. With 4 consecutive floats per thread, one warp also covers 16 rows instead of 4 when storing the transposed `As`, so the store conflict drops from 8-way to 2-way.

#### Step 2: double buffering

**Observation:** after step 1, every K step still had to *load → wait → store to shared → sync → compute → sync*. *Long Scoreboard* (1.16) and *Barrier* (0.49) were the main stalls that could be removed.

**Change:** two shared-memory buffers. While computing on one buffer, the next tile's `float4` loads are already in flight (held in registers) and are stored into the other buffer afterwards. Only one `__syncthreads()` per K step.

```cpp
load_global(0); store_smem(0); __syncthreads();
for (k0 = 0; k0 < K; k0 += BK) {
  if (has_next) load_global(k0 + BK);   // next tile: loads in flight
  compute(buf);                         // FFMAs on the current buffer
  if (has_next) store_smem(buf ^ 1);    // fill the other buffer
  __syncthreads();                      // one barrier per K step
  buf ^= 1;
}
```

`__launch_bounds__(256, 2)` keeps registers ≤ 128 so two blocks still fit per SM (the kernel uses 108).

| Metric (ncu, $2048^3$) | vec4 | dbuf | Change |
|:--|--:|--:|:--|
| Executed instructions | 347 M | 335 M | −3% |
| *Long Scoreboard* (cycles / instruction) | 1.16 | 0.09 | **−92%** |
| *Barrier* | 0.49 | 0.35 | −29% |
| Cycles per issued instruction | 7.02 | 5.16 | −26.5% |
| Issued instructions per cycle per scheduler | 0.57 | 0.65 | +15.2% |
| FMA pipe | 44.6% | 52.7% | |

**Why it works:** step 1 removed instructions; step 2 removes *waiting*. With only 2 blocks per SM (3–4 warps per scheduler), the GPU cannot hide global-load latency by switching warps. Double buffering lets the same warp keep doing FFMAs while its loads are on the way.

**What is left:** the 2-way bank conflict when reading the `B` fragment (*Short Scoreboard* is now the largest real stall), a non-coalesced write-back of $C$, and no warp-level tiling. cuBLAS is still 1.3× faster.

---

## What I learned

- **Find the bottleneck first, then fix exactly that.** Each step's speedup came from the stall that ncu showed was largest.
- **Count instructions, not just bytes.** Parts 2–3 were limited by how many load instructions could be issued, not by DRAM bandwidth. A 95% L1 hit rate does not help if every FMA still needs two load instructions.
- **Reuse data as close to the FP32 units as possible.** Cache reuse saves DRAM traffic, shared memory saves global loads, and only register reuse removes load instructions.
- **Higher occupancy is not always better.** The fastest kernels run at 27–33% occupancy. Short latency per instruction matters more.
- **Bigger tiles are not always better.** Block size changes how evenly the work is spread over 84 SMs and whether another block can run during a barrier.
- **Verify predictions with numbers.** Sectors per request (16.5 → 2.5), LDS per FMA (1.25 → 0.0625), bank-conflict wavefronts and issue rates were all derived by hand and matched ncu.

---

## Files

```
Lab1/
├── src/
│   ├── kernels.cuh          kernel registry + kPart4Chain
│   ├── kernels/
│   │   ├── naive.cuh        Part 1 (given)
│   │   ├── coalesced.cuh    Part 2
│   │   ├── smem.cuh         Part 3a
│   │   ├── reg2d.cuh        Part 3b
│   │   └── custom.cuh       Part 4: sgemm_vec4, sgemm_vec4_dbuf
│   ├── main.cu              benchmark harness (given)
│   └── common.cuh           helpers (given)
├── scripts/                 check_all.sh, grade.sh, profile.sh, ... (given)
├── Makefile
├── grade_final.txt          final grade.sh output
├── ptxas_info.txt           registers / shared memory per kernel
└── sgemm                    binary built on the lab server (sm_86)
```

Nsight Compute reports (~500 MB) and the report PDF are kept locally and not committed.

## Build and run

```bash
make ARCH=-arch=sm_86                                  # build (prints ptxas info to ptxas_info.txt)
./sgemm --list                                         # list kernels
./sgemm all 4096 4096 4096                             # benchmark every kernel
./sgemm custom_vec4_dbuf 4096 4096 4096                # benchmark one kernel
scripts/check_all.sh                                   # correctness on 15 shapes + compute-sanitizer
scripts/grade.sh                                       # full grading (Part 2/3 checks, Part 4 chain)
scripts/profile.sh custom_vec4_dbuf 2048 2048 2048     # nsys + ncu reports into reports/
```
