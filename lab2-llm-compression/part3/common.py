import torch
import torch.nn as nn

# the 7 Linear layers in every decoder layer that we compress
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def get_linears(model):
    """(name, module) of every target Linear, lm_head is not included"""
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, nn.Linear) and n.split(".")[-1] in TARGETS]


def record_base(model):
    """remember the original size before compressing"""
    model._base_linear_numel = {n: m.weight.numel() for n, m in get_linears(model)}
    model._linear_bits = {}  # name -> bits after compression


def layer_index(name):
    # "model.layers.12.mlp.up_proj" -> 12
    return int(name.split(".")[2])


def quantize_rtn(w, bits, group_size):
    """asymmetric group-wise round-to-nearest, returns the dequantized weight"""
    oc, ic = w.shape
    if group_size <= 0:
        group_size = ic  # per-channel
    g = w.float().view(oc, ic // group_size, group_size)
    w_min = g.amin(dim=-1, keepdim=True)
    w_max = g.amax(dim=-1, keepdim=True)
    q_max = 2 ** bits - 1
    scale = ((w_max - w_min) / q_max).clamp(min=1e-8)
    zero = torch.round(-w_min / scale)
    q = torch.clamp(torch.round(g / scale) + zero, 0, q_max)
    return ((q - zero) * scale).view(oc, ic).to(w.dtype)


def rtn_bits(numel, in_features, bits, group_size):
    """storage of one quantized Linear: codes + fp16 scale and a bits-bit zero per group"""
    if group_size <= 0:
        group_size = in_features
    n_groups = numel // group_size
    return numel * bits + n_groups * (16 + bits)


@torch.no_grad()
def quantize_model(model, bits, group_size, types=TARGETS, layers=None):
    """RTN-quantize the chosen Linear types (and layers) in place"""
    for name, lin in get_linears(model):
        if name.split(".")[-1] not in types:
            continue
        if layers is not None and layer_index(name) not in layers:
            continue
        lin.weight.data = quantize_rtn(lin.weight.data, bits, group_size)
        model._linear_bits[name] = rtn_bits(lin.weight.numel(), lin.in_features, bits, group_size)
