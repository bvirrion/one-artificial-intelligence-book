"""Numerical drift along the text: two approximations' error at each position of the block."""
import copy

import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.verify import ALLOWED, cached, full
from torch import nn

model, tok = base_model()
val = load_corpus("base").val
TEXTS = [val[i * 20_000: i * 20_000 + 128][None] for i in range(16)]  # sixteen whole blocks
tanh = copy.deepcopy(model)
for block in tanh.blocks:
    block.feed_forward[1] = nn.GELU(approximate="tanh")
PATHS = {"float16 keys and values": cached(model, kv_dtype=torch.float16),
         "tanh GELU": full(tanh)}

reference = [full(model)(ids) for ids in TEXTS]
error, flips = {}, {}
for name, path in PATHS.items():
    pairs = [(path(ids), r) for ids, r in zip(TEXTS, reference, strict=True)]
    error[name] = torch.stack([(g - r).abs().max(dim=1).values for g, r in pairs])
    flips[name] = sum(int((g[:, ALLOWED].argmax(1) != r[:, ALLOWED].argmax(1)).sum())
                      for g, r in pairs)

print("positions  float16 keys and values: mean  largest   tanh GELU: mean  largest")
for start in range(0, 128, 16):
    a, b = (error[name][:, start:start + 16] for name in PATHS)
    print(f"{start:3}-{start + 15:3}  {a.mean():30.1e}  {a.max():7.1e}  {b.mean():16.1e}  "
          f"{b.max():7.1e}")
print("top token changed: " + ", ".join(f"{name} {n} of 2048" for name, n in flips.items()))
