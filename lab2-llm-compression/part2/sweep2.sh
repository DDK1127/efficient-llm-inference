#!/bin/bash
# round 2: base model in bf16 (check fp16 overflow) + GPTQ baselines
python run_eval.py --dtype bfloat16
python sweep.py --method gptq --bits 4 --gs 128
python sweep.py --method gptq --bits 3 --gs 128
