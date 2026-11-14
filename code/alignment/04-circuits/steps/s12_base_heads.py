import torch
from lab.base_model import base_model
from lab.interp import run_with_cache

model, _ = base_model("base")
model.eval()
r = torch.randint(0, 512, (64, 32), generator=torch.Generator().manual_seed(7))
ids = torch.cat([r, r], 1)  # 32 random tokens, then the same 32 again
layers = model.cfg.layers
_, cache = run_with_cache(model, ids, [f"pattern.{b}" for b in range(layers)])
t = torch.arange(33, 64)  # second-copy positions with a token before them
print("head      previous token   same token   induction   (mean attention weight)")
for b in range(layers):
    p = cache[f"pattern.{b}"]  # (batch, head, query, key)
    for j in range(model.cfg.heads):
        prev = p[:, j, t, t - 1].mean()
        same = p[:, j, t, t].mean()
        induction = p[:, j, t, t - 31].mean()  # the token after this one's first copy
        print(f"head.{b}.{j}  {prev:14.2f}   {same:10.2f}   {induction:9.2f}")
