#!/bin/bash
# Part 3 round 2: derive thresholds on the reference model, then run AdaptQuant on Qwen3-4B
python derive.py --ref Qwen/Qwen2.5-1.5B --target-bits 5.2
python run_part3.py
