# case 2: GPTQ, q/k/v wbits-1 (2) and the others wbits (3), group size 128
import gptq

QKV = ("q_proj", "k_proj", "v_proj")


def compress(model, tok, rate, wbits):
    def cfg(name):
        t = name.split(".")[-1]
        return (wbits - 1 if t in QKV else wbits), 128
    gptq.gptq_model(model, tok, cfg)
