"""Exercise 7: the base model's mean loss by position, over 400 random validation windows of 128."""
import torch
import torch.nn.functional as F
from lab.base_model import base_model
from lab.corpus import load_corpus

model, _ = base_model()
val = load_corpus("base").val
starts = torch.randint(len(val) - 130, (400,), generator=torch.Generator().manual_seed(0))
w = torch.stack([val[s:s + 129] for s in starts])
with torch.no_grad():
    loss = F.cross_entropy(model(w[:, :-1]).flatten(0, 1), w[:, 1:].flatten(), reduction="none").view(400, 128)
by_position = loss.mean(0)
for a, b in ((0, 8), (8, 32), (32, 64), (64, 96), (96, 112), (112, 124), (124, 128)):
    print(f"positions {a:3d} to {b - 1:3d}: {by_position[a:b].mean():.4f}")
