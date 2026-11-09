import torch
from lab.base_model import SMALL
from lab.gpt import GPT
from lab.modern import tie_head

torch.manual_seed(1)
model = GPT(SMALL)
before = sum(p.numel() for p in model.parameters())
try:
    model.head.weight = model.token.weight.T  # the head maps d to n_v, so the transpose looks right
except TypeError as error:
    print(f"TypeError: {error}")
tie_head(model)
after = sum(p.numel() for p in model.parameters())
print(f"one tensor: {model.head.weight is model.token.weight}; parameters {before:,} -> {after:,} "
      f"({before - after:,} fewer, {(before - after) / before:.0%})")
logits = model(torch.zeros(1, 4, dtype=torch.long))
print(f"logits {tuple(logits.shape)}; the head computes h @ token.weight.T")
