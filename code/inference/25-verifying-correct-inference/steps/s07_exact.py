"""With both paths' logits, compare distributions exactly; count what sampling would need."""
import lab.speculative as spec
import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.quant import quantised_copy
from lab.verify import cached, full, samples_needed

model, tok = base_model()
val = load_corpus("base").val
TEXTS = [val[i * 40_000: i * 40_000 + 64][None] for i in range(8)]
PATHS = {"cached, one token a call": cached(model),
         "keys and values in float16": cached(model, kv_dtype=torch.float16),
         "weights rounded to 8 bits": full(quantised_copy(model, 8, axis=0))}


def probabilities(path):
    rows = [spec.probabilities(path(ids), 1.0) for ids in TEXTS]
    return torch.cat(rows).double()  # (512, 528): every position of the eight texts


p = probabilities(full(model))
print("path                         distance: median  largest  draws to see: median  largest")
for name, path in PATHS.items():
    q = probabilities(path)
    tv = 0.5 * (p - q).abs().sum(dim=1)  # one distance a position, exact: no draw at all
    middle, worst = tv.argsort()[len(tv) // 2], tv.argmax()
    need = [samples_needed(p[i].numpy(), q[i].numpy()) for i in (middle, worst)]
    shown = [f"{n:,}" if n else "over 10^9" for n in need]
    print(f"{name:28} {tv[middle]:16.1e}  {tv[worst]:7.1e}  {shown[0]:>20}  {shown[1]:>10}")
