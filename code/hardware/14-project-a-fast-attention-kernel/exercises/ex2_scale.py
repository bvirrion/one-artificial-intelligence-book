"""What a scale of 1/d does to attention weights, on random queries and keys of unit variance
and on the queries and keys of BASE's first layer for one validation window: the entropy of
each row of weights (nats; log T is uniform), its largest weight, averaged over the rows."""
import math

import torch
from lab.base_model import base_model
from lab.corpus import load_corpus

torch.set_num_threads(1)


def stats(q, k, scale):
    T = q.shape[-2]
    s = (q @ k.transpose(-2, -1) * scale).masked_fill(torch.ones(T, T).triu(1).bool(), -math.inf)
    p = s.softmax(-1)[..., 1:, :]                      # row 0 has one key: entropy 0 always
    entropy = -(p * p.clamp_min(1e-30).log()).sum(-1)
    return entropy.mean().item(), p.max(-1).values.mean().item()


g = torch.Generator().manual_seed(0)
q, k = torch.randn(2, 4, 128, 32, generator=g).unbind(0)
model, _ = base_model("base")
x = load_corpus().val[:128][None]
with torch.no_grad():
    h = model.blocks[0].norm1(model.token(x) + model.position(torch.arange(128)))
    a = model.blocks[0].attention
    bq, bk = a.split(a.query(h)), a.split(a.key(h))
print(f"uniform weights over 128 keys: entropy {math.log(128):.2f} at the last row")
for name, (qq, kk) in (("random", (q, k)), ("BASE layer 1", (bq, bk))):
    for label, scale in (("1/sqrt(d)", 32**-0.5), ("1/d", 1 / 32)):
        e, top = stats(qq, kk, scale)
        print(f"{name:12s}, scale {label:9s}: entropy {e:.3f} nats, largest weight {top:.3f}")
