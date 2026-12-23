#!/bin/bash
# Part 3: AdaptQuant on Qwen3-4B, per-tile MXFP4 / MXFP6 for weights and activations
cd "$(dirname "$0")"
pip install -r requirements.txt > pip.log 2>&1

# thresholds.json was derived once, offline, on Qwen/Qwen2.5-1.5B with b* = 5.6
# (python derive.py --target-bits 5.6 --out thresholds.json), no data of Qwen3-4B is used
python run_part3.py --thresholds thresholds.json 2> run.log
