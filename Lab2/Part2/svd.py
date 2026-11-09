import torch
import torch.nn as nn

import common
from layerwise import run_layerwise


class LowRankLinear(nn.Module):
    """y = u(v(x)), replaces one Linear [out, in] with v: in -> r and u: r -> out"""

    def __init__(self, u_weight, v_weight):
        super().__init__()
        r, n = v_weight.shape
        m = u_weight.shape[0]
        self.v = nn.Linear(n, r, bias=False, device=v_weight.device, dtype=v_weight.dtype)
        self.u = nn.Linear(r, m, bias=False, device=u_weight.device, dtype=u_weight.dtype)
        self.v.weight.data = v_weight
        self.u.weight.data = u_weight

    def forward(self, x):
        return self.u(self.v(x))


def whiten_svd(W, H, rank, damp=0.01):
    """activation-aware SVD (SVD-LLM): truncate W S instead of W, where H = S S^T"""
    W = W.float()
    n = H.shape[0]
    H = H + damp * torch.mean(torch.diag(H)) * torch.eye(n, device=H.device)
    S = torch.linalg.cholesky(H)  # lower triangular
    U, sig, Vt = torch.linalg.svd(W @ S, full_matrices=False)
    u = U[:, :rank] * sig[:rank]  # [m, r]
    # v = Vt_r S^-1, solve S^T v^T = Vt_r^T
    v = torch.linalg.solve_triangular(S.t(), Vt[:rank].t(), upper=True).t()  # [r, n]
    return u, v


def svd_layer(model, li, layer, H, keep, q_bits, q_types):
    """replace every target Linear with a low-rank pair keeping `keep` of its params,
    the factors of q_types are RTN-quantized to q_bits (per-channel), the others stay fp16"""
    for n, h in H.items():
        name = f"model.layers.{li}.{n}"
        lin = layer.get_submodule(n)
        m, k = lin.weight.shape
        rank = int(keep * m * k / (m + k))
        u, v = whiten_svd(lin.weight.data, h, rank)
        u, v = u.to(lin.weight.dtype), v.to(lin.weight.dtype)
        if n.split(".")[-1] in q_types:
            u = common.quantize_rtn(u, q_bits, -1)
            v = common.quantize_rtn(v, q_bits, -1)
            bits = common.rtn_bits(u.numel(), rank, q_bits, -1) + common.rtn_bits(v.numel(), k, q_bits, -1)
        else:
            bits = (u.numel() + v.numel()) * 16
        parent, child = n.rsplit(".", 1)
        setattr(layer.get_submodule(parent), child, LowRankLinear(u, v))
        model._linear_bits[name] = bits
        model._svd_saved = getattr(model, "_svd_saved", 0) + m * k - (u.numel() + v.numel())


def svd_model(model, tok, keep, q_bits=8, q_types=(), n_samples=128):
    run_layerwise(model, tok, lambda li, layer, H: svd_layer(model, li, layer, H, keep, q_bits, q_types),
                  n_samples)
