import torch
from lab.base_model import base_model
from lab.quant import matrices

model, tok = base_model()
parts = ["token.", "position.", "attention.", "feed_forward.", "head."]
everything = torch.cat([p.detach().abs().flatten() for _, p in matrices(model)])
median = everything.median()
print(f"{len(everything):,} weights in matrices; median |w| {median:.4f}")
print("part           weights  median |w|  below the median  below a tenth of it")
for part in parts:
    w = torch.cat([p.detach().abs().flatten() for _, p in matrices(model, [part])])
    print(f"{part[:-1]:13s} {len(w):8,d}  {w.median():10.4f}  {(w < median).float().mean():16.1%}"
          f"  {(w < median / 10).float().mean():18.1%}")
