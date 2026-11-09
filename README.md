# Edge AI

Labs for the Edge AI course at NYCU, Fall 2025.

| Lab | Topic |
|:---:|:------|
| [Lab0](Lab0) | Fine-tuning MobileNetV2 on CIFAR-10 and speeding up LLM inference with `torch.compile` |
| [Lab2](Lab2) | Compressing Qwen3-4B: linear quantization, GPTQ, low-rank SVD, structured pruning, and MX-format quantization (AdaptQuant) |

## Lab0 — PyTorch Basics and `torch.compile`

All work is in [`Lab0.ipynb`](Lab0/Lab0.ipynb).

### Part 1: MobileNetV2 on CIFAR-10

Fine-tunes an ImageNet-pretrained MobileNetV2 on CIFAR-10. Images are resized to 224×224, and the classifier head is replaced with a 10-class layer.

| | |
|:--|:--|
| Parameters | 2.24 M |
| MACs | 306 M |
| Optimizer | AdamW (lr `1e-4`, weight decay `1e-4`), batch size 128, 15 epochs |
| Test accuracy | **93.62%** |

The trained weights are saved as [`model.pt`](Lab0/model.pt) and exported to ONNX as [`model.onnx`](Lab0/model.onnx) (opset 17). Reloading `model.pt` gives the same accuracy.

### Part 2: Llama 3.2 1B with `torch.compile`

Compares the generation time of `meta-llama/Llama-3.2-1B-Instruct` (FP16, 128 tokens, 10 runs) with and without `torch.compile`, using a static KV cache and `mode="reduce-overhead"`.

| | Median time |
|:--|--:|
| Eager | 1.026 s |
| `torch.compile` | 0.641 s |
| **Speedup** | **1.60×** |

### GPU device query

[`devquery.cu`](Lab0/devquery.cu) prints the GPU's specs (compute capability, SM count, clocks, memory bus width, L2 cache size).

```bash
nvcc devquery.cu -o devquery
./devquery
```

### Running the notebook

Requires a CUDA GPU. CIFAR-10 is downloaded to `data/cifar10/` on the first run. Part 2 needs access to the [Llama 3.2 model](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) on Hugging Face and a login with `hf auth login`.
