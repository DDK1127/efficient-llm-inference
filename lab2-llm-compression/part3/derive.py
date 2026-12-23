# offline threshold derivation (Algorithm 1 of AdaptQuant), run once on a REFERENCE model,
# not on Qwen3-4B. The thresholds are saved to thresholds.json and reused unchanged.
import argparse
import json
import random

import numpy as np
import torch
from datasets import load_dataset

import common
import mx
from evaluate import load_model

STEP = 0.02
N_POS = int(4.5 / STEP) + 1  # grid 0, 0.02, ..., 4.5
CAP = N_POS  # threshold index meaning "never promote"


def tile_errors(x, w_col):
    """per-tile stat and normalized output errors e/E of FP4, FP6, NVFP4 (Eq. 8, 9)"""
    R, C = x.shape
    x = x.float()
    w = w_col.float() / w_col.float().mean()  # unit mean, cancels in e/E anyway

    def tile_sum(v):
        return (v * w[None, :]).reshape(R // 16, 16, C // 32, 32).sum(dim=(1, 3))

    E = tile_sum(x ** 2).clamp(min=1e-30)
    e4 = tile_sum((x - mx.mx_quant(x, "mxfp4")) ** 2) / E
    e6 = tile_sum((x - mx.mx_quant(x, "mxfp6")) ** 2) / E
    env = tile_sum((x - mx.nvfp4_quant(x)) ** 2) / E
    pos = (mx.tile_stat(x) / STEP).floor().clamp(0, N_POS - 1).long()
    return pos.flatten(), e4.flatten(), e6.flatten(), env.flatten()


class Hist:
    """per-layer arrays indexed by grid position: tile count and summed e/E of each format"""

    def __init__(self, dev):
        self.n = torch.zeros(N_POS, device=dev)
        self.e4 = torch.zeros(N_POS, device=dev)
        self.e6 = torch.zeros(N_POS, device=dev)
        self.env = torch.zeros(N_POS, device=dev)

    def add(self, pos, e4, e6, env):
        self.n.index_add_(0, pos, torch.ones_like(e4))
        self.e4.index_add_(0, pos, e4)
        self.e6.index_add_(0, pos, e6)
        self.env.index_add_(0, pos, env)


def solve(hists, slack):
    """for each projection type: the largest t1 (cheapest) with err <= 10^(s/10) * NVFP4 err for every layer"""
    out, bits_num, bits_den = {}, 0.0, 0.0
    for p in common.TARGETS:
        hs = [h for name, h in hists.items() if name.endswith(p)]
        n = sum(h.n.cpu().numpy() for h in hs).astype(np.float64)
        ok = np.ones(CAP + 1, dtype=bool)  # index i = number of grid positions sent to FP4
        for h in hs:
            c4 = np.concatenate([[0.0], np.cumsum(h.e4.cpu().numpy())])
            c6 = np.concatenate([[0.0], np.cumsum(h.e6.cpu().numpy())])
            err = c4 + (c6[-1] - c6)  # positions < i in FP4, the rest in FP6
            ok &= err <= 10 ** (slack / 10) * h.env.sum().item()
        best = int(np.nonzero(ok)[0].max()) if ok.any() else 0
        frac6 = float(n[best:].sum() / n.sum())
        out[p] = {"t1": best * STEP if best < CAP else None, "fp6_frac": float(frac6)}
        bits_num += mx.adaptive_bits(frac6) * n.sum()
        bits_den += n.sum()
    return out, float(bits_num / bits_den)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="Qwen/Qwen2.5-1.5B")  # reference model, NOT the target
    ap.add_argument("--target-bits", type=float, default=5.2)  # b*: mean of weight and activation bits
    ap.add_argument("--out", default="thresholds.json")
    args = ap.parse_args()

    model, tok = load_model(args.ref)
    dev = next(model.parameters()).device
    lins = dict(common.get_linears(model))
    act_h = {n: Hist(dev) for n in lins}
    wt_h = {n: Hist(dev) for n in lins}
    M = {n: torch.zeros(m.in_features, device=dev) for n, m in lins.items()}

    def make_hook(n, lin):
        def hook(mod, inp):
            x = inp[0].reshape(-1, inp[0].shape[-1])
            M[n] += x.float().pow(2).sum(0)  # diag(X^T X)
            act_h[n].add(*tile_errors(x, lin.weight.float().pow(2).sum(0)))  # w_c = ||W[:, c]||^2
        return hook

    for n, lin in lins.items():
        lin.register_forward_pre_hook(make_hook(n, lin))

    # one 2048-token sequence from the wikitext-2 TRAIN split
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    ids = tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids
    random.seed(0)
    i = random.randint(0, ids.shape[1] - 2049)
    model(ids[:, i:i + 2048].to(dev))

    for n, lin in lins.items():
        wt_h[n].add(*tile_errors(lin.weight.data, M[n]))  # w_c = (X^T X)_cc

    act, b_a = solve(act_h, 0.0)  # activations at NVFP4 parity
    b_w = 2 * args.target_bits - b_a
    lo, hi = -30.0, 60.0  # bits are non-increasing in the slack
    for _ in range(48):
        s = (lo + hi) / 2
        _, b = solve(wt_h, s)
        lo, hi = (lo, s) if b <= b_w else (s, hi)
    wt, b_w_real = solve(wt_h, hi)

    res = {"reference_model": args.ref, "target_bits": args.target_bits,
           "act": act, "act_bits": b_a, "weight": wt, "weight_bits": b_w_real, "weight_slack_db": hi}
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
