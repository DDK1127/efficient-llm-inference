# case 1: GPTQ, MLP wbits (4) and attention wbits-1 (3), group size 128
import gptq

ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")


def compress(model, tok, rate, wbits):
    def cfg(name):
        t = name.split(".")[-1]
        return (wbits - 1 if t in ATTN else wbits), 128
    gptq.gptq_model(model, tok, cfg)
