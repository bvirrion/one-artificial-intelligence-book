import torch
from lab.base_model import base_model
from lab.interp import run_with_cache

model, tok = base_model("base")
ids = torch.tensor([tok.encode("The proof in the coming chap")])
words = [tok.decode([i]) for i in ids[0].tolist()]
_, cache = run_with_cache(model, ids, [f"pattern.{b}" for b in range(4)])
rows = []
for b in range(4):
    weights = cache[f"pattern.{b}"][0, :, -1]  # (heads, positions), from the last position
    for j in range(4):
        w, src = weights[j].max(0)
        rows.append((w.item(), f"head.{b}.{j}", words[src]))
print("where the last position 'ap' looks, the five most concentrated heads:")
for w, name, word in sorted(rows, reverse=True)[:5]:
    print(f"  {name}  {w:.2f} of its weight on {word!r}")
