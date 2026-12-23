# case 3: activation-aware SVD removes `rate` of the params of every Linear,
# then the MLP factors are quantized to wbits (8), attention factors stay fp16
import svd

MLP = ("gate_proj", "up_proj", "down_proj")


def compress(model, tok, rate, wbits):
    q_types = MLP if wbits < 16 else ()
    svd.svd_model(model, tok, keep=1 - rate, q_bits=wbits, q_types=q_types)
    base = sum(model._base_linear_numel.values())
    print(f"svd compression ratio: {model._svd_saved / base:.2%}")
