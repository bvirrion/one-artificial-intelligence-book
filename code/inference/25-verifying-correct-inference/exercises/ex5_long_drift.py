"""Exercise 5: float16 keys and values along 1,024 positions of LATENCY, an untrained model with a long block."""
from dataclasses import replace

import torch
from lab.base_model import BASE
from lab.corpus import load_corpus
from lab.export import latency_model
from lab.verify import cached, full

model = latency_model(replace(BASE, block_size=1024))
val = load_corpus("base").val
texts = [val[i * 100_000: i * 100_000 + 1024][None] for i in range(2)]
errors = torch.stack([(cached(model, kv_dtype=torch.float16)(x) - full(model)(x)).abs().max(dim=1).values
                      for x in texts])  # (2, 1024)
scale = max(full(model)(x).abs().max().item() for x in texts)
print(f"largest logit {scale:.3f}")
for start in range(0, 1024, 128):
    part = errors[:, start:start + 128]
    print(f"positions {start:4}-{start + 127:4}: mean {part.mean():.2e}, largest {part.max():.2e}")
