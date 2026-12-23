#!/bin/bash
# Part 2 entry point: install packages, compress Qwen3-4B for the 4 cases, print ratio and ppl
cd "$(dirname "$0")"
mkdir -p logs
pip install -r requirements.txt > logs/pip.log 2>&1

# run_case <case> <rate> <wbits>, progress and details go to logs/case<N>.log
run_case() {
    out=$(python run_eval.py --case $1 --rate $2 --wbits $3 2> logs/case$1.log)
    echo "Case $1"
    echo "Compression Ratio: $(echo "$out" | awk '/^comp_rate:/ {print $2}')"
    echo "PPL: $(echo "$out" | awk '/^ppl:/ {print $2}')"
    echo
}

run_case 1 0.75 4   # GPTQ: MLP 4-bit, attention 3-bit
run_case 2 0.81 3   # GPTQ: q/k/v 2-bit, others 3-bit
run_case 3 0.21 8   # SVD 21% of every Linear, MLP factors 8-bit
run_case 4 0.20 3   # prune 20% (MLP neurons), MLP 3-bit, attention 2-bit
