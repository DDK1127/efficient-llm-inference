import torch

import common
from layerwise import run_layerwise


def quant_dequant(w, scale, zero, q_max):
    q = torch.clamp(torch.round(w / scale) + zero, 0, q_max)
    return (q - zero) * scale


def gptq_linear(W, H, bits, group_size, damp=0.01):
    """GPTQ for one weight [oc, ic] with hessian H [ic, ic], returns the dequantized weight"""
    W = W.clone().float()
    H = H.clone()
    oc, ic = W.shape
    if group_size <= 0:
        group_size = ic
    q_max = 2 ** bits - 1

    dead = torch.diag(H) == 0  # inputs that are always 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(ic, device=W.device)
    # upper cholesky of H^-1
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)

    Q = torch.zeros_like(W)
    for i1 in range(0, ic, group_size):  # one block = one group
        i2 = i1 + group_size
        W1 = W[:, i1:i2].clone()
        Hinv1 = Hinv[i1:i2, i1:i2]
        Err1 = torch.zeros_like(W1)

        # group params from the (already updated) weights of this group
        w_min = W1.amin(dim=1, keepdim=True)
        w_max = W1.amax(dim=1, keepdim=True)
        scale = ((w_max - w_min) / q_max).clamp(min=1e-8)
        zero = torch.round(-w_min / scale)

        for i in range(group_size):
            w = W1[:, i:i + 1]
            q = quant_dequant(w, scale, zero, q_max)
            Q[:, i1 + i:i1 + i + 1] = q
            err = (w - q) / Hinv1[i, i]
            W1[:, i:] -= err @ Hinv1[i:i + 1, i:]  # push the error to the columns not quantized yet
            Err1[:, i:i + 1] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]  # and to the later groups
    return Q


def gptq_layer(model, li, layer, H, get_cfg):
    """GPTQ every target Linear of one decoder layer, get_cfg(name) -> (bits, gs) or None"""
    for n, h in H.items():
        name = f"model.layers.{li}.{n}"
        cfg = get_cfg(name)
        if cfg is None:
            continue
        bits, gs = cfg
        m = layer.get_submodule(n)
        m.weight.data = gptq_linear(m.weight.data, h, bits, gs).to(m.weight.dtype)
        model._linear_bits[name] = common.rtn_bits(m.weight.numel(), m.in_features, bits, gs)


def gptq_model(model, tok, get_cfg, n_samples=128):
    run_layerwise(model, tok, lambda li, layer, H: gptq_layer(model, li, layer, H, get_cfg), n_samples)
