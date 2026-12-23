#!/bin/bash
# Part 3 round 1: uniform MX formats (reference points, some are over the 5.3-bit budget)
# the paper reports Qwen3-4B uniform MXFP4 (W4A4) = 18.20, so line 4 checks our MX quantizer
python baseline.py --wfmt mxfp4 --afmt fp16
python baseline.py --wfmt mxfp4 --afmt mxfp6
python baseline.py --wfmt mxfp6 --afmt mxfp4
python baseline.py --wfmt mxfp4 --afmt mxfp4
python baseline.py --wfmt mxfp6 --afmt mxfp6
