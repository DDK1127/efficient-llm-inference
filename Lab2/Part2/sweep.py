# quick experiments: quantize Linear layers with RTN or GPTQ and print ppl / ratio
import argparse

import common
import gptq
from evaluate import compression_rate, eval_ppl_wikitext2, load_model

ap = argparse.ArgumentParser()
ap.add_argument("--method", default="rtn", choices=["rtn", "gptq"])
ap.add_argument("--bits", type=int, default=4)
ap.add_argument("--gs", type=int, default=128)  # group size, <= 0 means per-channel
ap.add_argument("--types", default="all")  # only quantize these types, e.g. "gate_proj,up_proj"
ap.add_argument("--low", default="")  # these types use --low-bits instead, e.g. "q_proj,k_proj"
ap.add_argument("--low-bits", type=int, default=3)
ap.add_argument("--nsamples", type=int, default=128)
args = ap.parse_args()

types = common.TARGETS if args.types == "all" else tuple(args.types.split(","))
low = tuple(args.low.split(",")) if args.low else ()


def cfg(name):
    t = name.split(".")[-1]
    if t not in types:
        return None
    return (args.low_bits if t in low else args.bits), args.gs


model, tok = load_model()
common.record_base(model)
if args.method == "rtn":
    for t in types:
        bits = args.low_bits if t in low else args.bits
        common.quantize_model(model, bits, args.gs, (t,))
else:
    gptq.gptq_model(model, tok, cfg, args.nsamples)
ppl = eval_ppl_wikitext2(model, tok)
print(f"method={args.method} bits={args.bits} gs={args.gs} types={args.types} "
      f"low={args.low or '-'}@{args.low_bits} ppl={ppl:.4f} rate={compression_rate(model):.2%}", flush=True)
