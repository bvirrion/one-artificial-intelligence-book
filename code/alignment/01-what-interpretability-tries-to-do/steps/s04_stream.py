import torch
from lab.base_model import base_model
from lab.corpus import batch, load_corpus
from lab.interp import run_with_cache

model, tok = base_model("base")
val = load_corpus("base").val
x, _ = batch(val, 128, 256, torch.Generator().manual_seed(11))  # 256 windows of 128
_, c = run_with_cache(model, x)


def size(t):  # mean norm of one position's vector
    return t.norm(dim=-1).mean().item()


stream = c["embed"]
print(f"embed             writes {size(c['embed']):5.1f}   stream {size(stream):5.1f}")
for b in range(4):
    for part in ("attn", "mlp"):
        stream = stream + c[f"{part}.{b}"]
        print(f"block {b} {part:<4}      writes {size(c[f'{part}.{b}']):5.1f}"
              f"   stream {size(stream):5.1f}")
gap = (stream - c["resid.3"]).abs().max().item()
print(f"embed + every write against resid.3: largest difference {gap:.1e}")
print(f"the final norm hands the head vectors of norm {size(c['final']):.1f}")
