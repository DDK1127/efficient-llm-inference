import torch
import torch.nn as nn

import common
from gptq import gptq_layer
from layerwise import run_layerwise


def new_linear(weight):
    out_f, in_f = weight.shape
    lin = nn.Linear(in_f, out_f, bias=False, device=weight.device, dtype=weight.dtype)
    lin.weight.data = weight.contiguous()
    return lin


def prune_mlp(layer, H, n_keep):
    """structured pruning: keep the n_keep most important MLP neurons
    score of neuron j = ||W_down[:, j]|| * ||h_j||  (h = input of down_proj)"""
    mlp = layer.mlp
    Wd = mlp.down_proj.weight.data
    score = Wd.float().norm(dim=0) * torch.diag(H["mlp.down_proj"]).sqrt()
    keep = torch.topk(score, n_keep).indices.sort().values
    mlp.gate_proj = new_linear(mlp.gate_proj.weight.data[keep])
    mlp.up_proj = new_linear(mlp.up_proj.weight.data[keep])
    mlp.down_proj = new_linear(Wd[:, keep])
    H["mlp.down_proj"] = H["mlp.down_proj"][keep][:, keep]


def prune_layer(model, li, layer, H, n_keep, get_cfg):
    prune_mlp(layer, H, n_keep)
    if get_cfg is not None:
        gptq_layer(model, li, layer, H, get_cfg)
    # layers that were not quantized are stored in fp16
    for n in H:
        name = f"model.layers.{li}.{n}"
        if name not in model._linear_bits:
            model._linear_bits[name] = layer.get_submodule(n).weight.numel() * 16


def prune_model(model, tok, n_keep, get_cfg=None, n_samples=128):
    run_layerwise(model, tok, lambda li, layer, H: prune_layer(model, li, layer, H, n_keep, get_cfg),
                  n_samples)


def pruning_rate(model):
    """removed params / original params of the target Linear layers"""
    base = sum(model._base_linear_numel.values())
    now = sum(m.weight.numel() for _, m in common.get_linears(model))
    return 1 - now / base
