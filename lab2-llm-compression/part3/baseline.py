# baseline: one MX format for all weights and one for all activations (no tile selection)
import argparse

import torch

import common
import mx
from evaluate import eval_ppl_wikitext2, load_model

ap = argparse.ArgumentParser()
ap.add_argument("--wfmt", default="mxfp4")
ap.add_argument("--afmt", default="mxfp6")
args = ap.parse_args()

model, tok = load_model()
with torch.no_grad():
    for name, lin in common.get_linears(model):
        lin.weight.data = mx.mx_quant(lin.weight.data, args.wfmt)  # blocks along the input dim
        # quantize the input activation of every target Linear
        lin.register_forward_pre_hook(lambda mod, inp: (mx.mx_quant(inp[0], args.afmt),))

ppl = eval_ppl_wikitext2(model, tok)
w_bits, a_bits = mx.fmt_bits(args.wfmt), mx.fmt_bits(args.afmt)
print(f"W={args.wfmt} A={args.afmt} ppl={ppl:.4f} "
      f"bits=({w_bits:.2f}+{a_bits:.2f})/2={(w_bits + a_bits) / 2:.3f}", flush=True)
