#!/bin/bash
# Part 3 round 3: larger bit targets b* on the reference model, then check the realized bits on Qwen3-4B
for b in 5.4 5.5 5.6 5.7; do
    python derive.py --target-bits $b --out th_$b.json > /dev/null
    echo "b*=$b"
    python run_part3.py --thresholds th_$b.json
done
