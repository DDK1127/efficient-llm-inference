#!/bin/bash
# round 4: case 3 (SVD) and case 4 (pruning), with and without quantization
# stderr (progress, svd / pruning rate) goes to sweep4.err
python run_eval.py --case 3 --rate 0.21 --wbits 16
python run_eval.py --case 3 --rate 0.21 --wbits 8
python run_eval.py --case 4 --rate 0.2 --wbits 16
python run_eval.py --case 4 --rate 0.2 --wbits 3
