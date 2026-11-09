# AdaptQuant on Qwen3-4B: per-tile FP4/FP6 for weights and activations,
# thresholds come from thresholds.json (derived once on a different model), no calibration data
import argparse
import json

import torch

import common
import mx
from evaluate import eval_ppl_wikitext2, load_model


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresholds", default="thresholds.json")
    args = ap.parse_args()
    th = json.load(open(args.thresholds))

    def t1(operand, name):
        t = th[operand][name.split(".")[-1]]["t1"]
        return float("inf") if t is None else t  # None means every tile stays FP4

    model, tok = load_model()
    cnt = {"w6": 0, "w": 0, "a6": 0, "a": 0}

    for name, lin in common.get_linears(model):
        # weights: done once, only looks at the weights themselves
        q, n6, n = mx.adaptive_quant(lin.weight.data, t1("weight", name))
        lin.weight.data = q.to(lin.weight.dtype)
        cnt["w6"] += n6
        cnt["w"] += n

        # activations: decided on the fly for every input
        def hook(mod, inp, t=t1("act", name)):
            x = inp[0]
            q, n6, n = mx.adaptive_quant(x.reshape(-1, x.shape[-1]), t)
            cnt["a6"] += n6
            cnt["a"] += n
            return (q.reshape(x.shape).to(x.dtype),)

        lin.register_forward_pre_hook(hook)

    ppl = eval_ppl_wikitext2(model, tok)
    w_bits = mx.adaptive_bits(cnt["w6"] / cnt["w"])
    a_bits = mx.adaptive_bits(cnt["a6"] / cnt["a"])
    print(f"ppl: {ppl:.4f}")
    print(f"weight bits: {w_bits:.3f} (fp6 tiles {cnt['w6'] / cnt['w']:.2%})")
    print(f"activation bits: {a_bits:.3f} (fp6 tiles {cnt['a6'] / cnt['a']:.2%})")
    print(f"effective bit rate: ({w_bits:.3f} + {a_bits:.3f}) / 2 = {(w_bits + a_bits) / 2:.3f}")
    print(f"peak gpu memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
