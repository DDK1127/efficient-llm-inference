import math

import torch

# name: (exponent bits, mantissa bits, max value, block size)
# every block of 32 values shares one 8-bit power-of-two scale (E8M0)
FORMATS = {
    "mxfp4": (2, 1, 6.0, 32),    # E2M1
    "mxfp6": (2, 3, 7.5, 32),    # E2M3
    "mxfp8": (4, 3, 448.0, 32),  # E4M3
}
SCALE_BITS = 8


def fmt_bits(fmt):
    """bits per value including the shared scale, e.g. mxfp4 -> 4 + 8/32 = 4.25"""
    if fmt == "fp16":
        return 16.0
    e, m, _, bs = FORMATS[fmt]
    return 1 + e + m + SCALE_BITS / bs


def fp_round(x, e_bits, m_bits, max_val):
    """round to the nearest value of a small float format (with subnormals, saturating)"""
    bias = 2 ** (e_bits - 1) - 1
    e_min = 1 - bias
    a = x.abs().clamp(max=max_val)
    e = torch.floor(torch.log2(a.clamp(min=1e-30))).clamp(min=e_min)
    step = 2.0 ** (e - m_bits)  # spacing of the grid around a
    q = (torch.round(a / step) * step).clamp(max=max_val)
    return torch.sign(x) * q


def mx_quant(x, fmt):
    """fake-quantize x with an MX format, blocks of 32 along the last dim"""
    if fmt == "fp16":
        return x
    e_bits, m_bits, max_val, bs = FORMATS[fmt]
    shape = x.shape
    g = x.float().reshape(-1, bs)
    amax = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
    e_max = math.floor(math.log2(max_val))  # largest exponent of the element format
    scale = 2.0 ** (torch.floor(torch.log2(amax)) - e_max)  # OCP MX rule
    return (fp_round(g / scale, e_bits, m_bits, max_val) * scale).reshape(shape).to(x.dtype)


def nvfp4_quant(x):
    """NVFP4: blocks of 16, E4M3 block scale, plus one fp32 scale per tensor (reference only)"""
    shape = x.shape
    g = x.float().reshape(-1, 16)
    t_amax = g.abs().max().clamp(min=1e-30)
    t_scale = t_amax / (448.0 * 6.0)  # so every block scale fits in E4M3
    amax = g.abs().amax(dim=-1, keepdim=True)
    s = fp_round(amax / 6.0 / t_scale, 4, 3, 448.0).clamp(min=2 ** -9) * t_scale
    return (fp_round(g / s, 2, 1, 6.0) * s).reshape(shape)


# ---------------------------------------------------------------------------
# AdaptQuant: one element format per 16 x 32 tile
# ---------------------------------------------------------------------------
TILE_R, TILE_C = 16, 32


def tile_stat(x):
    """stat = log2(amax / rms) of every 16 x 32 tile of a 2D tensor -> [R/16, C/32]"""
    R, C = x.shape
    t = x.float().reshape(R // TILE_R, TILE_R, C // TILE_C, TILE_C)
    amax = t.abs().amax(dim=(1, 3))
    rms = t.pow(2).mean(dim=(1, 3)).sqrt()
    return torch.log2(amax / rms.clamp(min=1e-30)).nan_to_num(0.0)


def adaptive_quant(x, t1):
    """FP4 for tiles with stat < t1, FP6 for the others; returns (dequantized x, #fp6 tiles, #tiles)"""
    R, C = x.shape
    use6 = tile_stat(x) >= t1
    mask = use6[:, None, :, None].expand(-1, TILE_R, -1, TILE_C).reshape(R, C)
    q = torch.where(mask, mx_quant(x, "mxfp6"), mx_quant(x, "mxfp4"))
    return q, int(use6.sum()), use6.numel()


def adaptive_bits(fp6_frac):
    """effective bits per value: element + E8M0 scale, plus a 1-bit format flag per 512-value tile"""
    return fmt_bits("mxfp4") + (fmt_bits("mxfp6") - fmt_bits("mxfp4")) * fp6_frac + 1 / (TILE_R * TILE_C)
