#!/bin/bash
# round 1: uniform RTN baselines + 3-bit sensitivity of each Linear type
python sweep.py --bits 4 --gs 128
python sweep.py --bits 3 --gs 128
for t in q_proj k_proj v_proj o_proj gate_proj up_proj down_proj; do
    python sweep.py --bits 3 --gs 128 --types $t
done
