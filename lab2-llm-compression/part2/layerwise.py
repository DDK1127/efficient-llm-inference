import math
import random

import torch
import torch.nn as nn
from datasets import load_dataset

import common


def get_calib(tok, n_samples=128, seqlen=2048, seed=0):
    """random 2048-token windows from the wikitext-2 TRAIN split (not the test split)"""
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    ids = tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids
    random.seed(seed)
    samples = []
    for _ in range(n_samples):
        i = random.randint(0, ids.shape[1] - seqlen - 1)
        samples.append(ids[:, i:i + seqlen])
    return samples


@torch.no_grad()
def run_layerwise(model, tok, process, n_samples=128, seed=0):
    """go through the decoder layers one by one:
    collect H = 2/N * sum(x x^T) of every target Linear, call process(li, layer, H) to
    compress the layer in place, then feed the compressed layer's output to the next layer"""
    dev = next(model.parameters()).device
    layers = model.model.layers
    samples = get_calib(tok, n_samples, seed=seed)

    # catch the inputs of layer 0
    inps, kw = [], {}

    class Catcher(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
            self.attention_type = getattr(m, "attention_type", "full_attention")

        def forward(self, x, **kwargs):
            inps.append(x)
            kw.update(kwargs)
            raise ValueError

    layers[0] = Catcher(layers[0])
    for s in samples:
        try:
            model(s.to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].m
    torch.cuda.empty_cache()

    for li, layer in enumerate(layers):
        lins = {n: m for n, m in layer.named_modules()
                if isinstance(m, nn.Linear) and n.split(".")[-1] in common.TARGETS}
        H = {n: torch.zeros(m.in_features, m.in_features, device=dev) for n, m in lins.items()}
        cnt = {n: 0 for n in lins}

        def make_hook(n):
            def hook(mod, inp, out):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                k = x.shape[0]
                H[n] *= cnt[n] / (cnt[n] + k)
                cnt[n] += k
                x = math.sqrt(2 / cnt[n]) * x
                H[n] += x.t() @ x
            return hook

        handles = [m.register_forward_hook(make_hook(n)) for n, m in lins.items()]
        for x in inps:
            layer(x, **kw)
        for h in handles:
            h.remove()

        # H keys are like "mlp.down_proj", full name is model.layers.{li}.mlp.down_proj
        process(li, layer, H)
        del H
        torch.cuda.empty_cache()

        outs = []
        for x in inps:
            y = layer(x, **kw)
            outs.append(y[0] if isinstance(y, tuple) else y)
        inps = outs
        print(f"layer {li} done", flush=True)
