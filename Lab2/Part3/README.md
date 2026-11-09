# Part 3: Calibration-Free PTQ (AdaptQuant reproduction)

AdaptQuant on `Qwen/Qwen3-4B`: every 16 x 32 tile of every weight and every input activation of the
252 target Linear layers is stored in MXFP4 or MXFP6 (OCP MX, 32-value blocks with an E8M0 scale).
A tile becomes MXFP6 when `log2(amax / rms)` of the tile is at least a threshold `t1`.
The thresholds (one per projection type and operand) were derived once on a different model,
`Qwen/Qwen2.5-1.5B`, and are used unchanged here, so no data of Qwen3-4B is needed.
Quantization is simulated (fake quantization), since the T4 has no MX hardware.

## Result

| PPL | Weight bits | Activation bits | Effective bit rate |
|---:|---:|---:|---:|
| 14.3631 | 5.363 | 5.121 | (5.363 + 5.121) / 2 = **5.242** |

## 1. Environment

Python 3.11 with `torch==2.5.1+cu121`, for example:

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

## 2. Install dependencies, run, and evaluate

```bash
bash run.sh
```

`run.sh` does everything:

1. `pip install -r requirements.txt` (log in `pip.log`). `transformers` is pinned to 4.57.6,
   because 5.x needs torch >= 2.6.
2. `python run_part3.py --thresholds thresholds.json`: loads Qwen3-4B (downloaded from Hugging Face
   on the first run), quantizes the weights, adds the activation quantizers, and computes the
   WikiText-2 test PPL with the provided `eval_ppl_wikitext2()` (2048-token windows, FP16).
   Progress goes to `run.log`.

Expected output (about 4 minutes on an RTX A6000, peak GPU memory 10.4 GB):

```text
ppl: 14.3631
weight bits: 5.363 (fp6 tiles 55.54%)
activation bits: 5.121 (fp6 tiles 43.47%)
effective bit rate: (5.363 + 5.121) / 2 = 5.242
peak gpu memory: 10.4 GB
```

## 3. Re-derive the thresholds (optional)

`thresholds.json` is the output of the one-time offline derivation (Algorithm 1 of the paper)
on the reference model. To produce it again:

```bash
python derive.py --ref Qwen/Qwen2.5-1.5B --target-bits 5.6 --out thresholds.json
```

This runs one 2048-token sequence from the WikiText-2 **train** split through Qwen2.5-1.5B
(about 1 minute). It never touches Qwen3-4B.

## Bit accounting

- MXFP4 = 4 + 8/32 = 4.25 bits, MXFP6 = 6 + 8/32 = 6.25 bits per value (element + shared E8M0 scale).
- Each 512-value tile also needs a 1-bit format flag, 1/512 bit per value.
- Weight bits = 4.25 + 2 x (fraction of FP6 weight tiles) + 1/512, over all 252 target layers.
- Activation bits = the same formula over all activation tiles seen during the PPL evaluation.
- Effective bit rate = (weight bits + activation bits) / 2 <= 5.3.

## Files

| File | Content |
|:---|:---|
| `run.sh` | entry point |
| `run_part3.py` | applies AdaptQuant to Qwen3-4B and evaluates it |
| `mx.py` | MXFP4/6/8 and NVFP4 fake quantization, tile statistic, per-tile format selection |
| `derive.py` | offline threshold derivation on the reference model |
| `thresholds.json` | derived thresholds (`b* = 5.6`) |
| `common.py`, `evaluate.py` | target layer list and the provided PPL evaluation |
| `requirements.txt` | pinned packages |
| `314553040_report.pdf` | report |
