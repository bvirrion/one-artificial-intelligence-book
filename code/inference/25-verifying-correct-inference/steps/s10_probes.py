"""A fleet of four replicas, one with a flipped bit: the mean loss of traffic, and probes."""
import copy
import struct

import torch
import torch.nn.functional as F
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.verify import full

model, tok = base_model()
val = load_corpus("base").val
TOL = 1e-4


def flip(x, bit):
    """x with one bit of its float32 pattern inverted."""
    as_int = struct.unpack("<I", struct.pack("<f", x))[0]
    return struct.unpack("<f", struct.pack("<I", as_int ^ 1 << bit))[0]


def loss(weights, x):
    with torch.no_grad():
        return F.cross_entropy(weights(x[None, :-1])[0], x[1:]).item()


fleet = [copy.deepcopy(model) for _ in range(4)]
w = fleet[2].blocks[2].feed_forward[0].weight.data.view(-1)
i = int(w.abs().argmax())
w[i] = flip(w[i].item(), 22)  # replica 2: 0.547 becomes 0.797, as in s02
PROBES = [val[i * 50_000 + 7: i * 50_000 + 39][None] for i in range(4)]  # fixed at release
golden = [full(model)(ids) for ids in PROBES]  # their logits, kept with the release

print("replica  traffic: mean loss  standard error  probes: largest difference  passed")
for r, replica in enumerate(fleet):
    traffic = [val[100_000 * r + 641 * j:][:65] for j in range(50)]  # its own requests
    losses = torch.tensor([loss(replica, x) for x in traffic])
    diff = max((full(replica)(x) - g).abs().max().item()
               for x, g in zip(PROBES, golden, strict=True))
    print(f"{r:7}  {losses.mean():18.4f}  {losses.std() / 50**0.5:14.4f}  {diff:26.1e}  "
          f"{diff <= TOL!s:>6}")
same = [val[200_000 + 641 * j:][:65] for j in range(50)]  # one traffic through both weights
change = sum(loss(fleet[2], x) - loss(model, x) for x in same) / 50
print(f"the same 50 windows through replica 2 and healthy weights: loss {change:+.5f}")
