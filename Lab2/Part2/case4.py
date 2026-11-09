# case 4: structured pruning of MLP neurons (at least `rate` of all params),
# then GPTQ with MLP wbits (3) and attention wbits-1 (2), group size 128
import math

import prune

ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")


def compress(model, tok, rate, wbits):
    cfg = model.config
    per_layer = sum(model._base_linear_numel.values()) / cfg.num_hidden_layers
    n_remove = math.ceil(rate * per_layer / (3 * cfg.hidden_size))  # one neuron = 3 * hidden params
    n_keep = (cfg.intermediate_size - n_remove) // 128 * 128  # multiple of the group size

    def get_cfg(name):
        t = name.split(".")[-1]
        return (wbits - 1 if t in ATTN else wbits), 128

    prune.prune_model(model, tok, n_keep, get_cfg if wbits < 16 else None)
    print(f"kept neurons: {n_keep} / {cfg.intermediate_size}, pruning rate: {prune.pruning_rate(model):.2%}")
