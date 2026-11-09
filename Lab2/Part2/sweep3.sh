#!/bin/bash
# round 3: GPTQ mixed precision candidates for case 1 and case 2
# case 1: attention 3-bit, MLP 4-bit
python sweep.py --method gptq --bits 4 --low q_proj,k_proj,v_proj,o_proj --low-bits 3
# case 1: only q/k/v 3-bit (ratio just above 75%)
python sweep.py --method gptq --bits 4 --low q_proj,k_proj,v_proj --low-bits 3
# case 2: q/k/v 2-bit, others 3-bit
python sweep.py --method gptq --bits 3 --low q_proj,k_proj,v_proj --low-bits 2
# case 2: all attention 2-bit, MLP 3-bit
python sweep.py --method gptq --bits 3 --low q_proj,k_proj,v_proj,o_proj --low-bits 2
