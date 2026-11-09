"""Exercise 8: 200 random single-bit flips in BASE's weights, against four probes and the mean loss."""
import copy
import random
import struct

import torch
import torch.nn.functional as F
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.verify import ALLOWED, full

model, tok = base_model()
val = load_corpus("base").val
PROBES = [val[i * 50_000 + 7: i * 50_000 + 39][None] for i in range(4)]
WINDOWS = [val[200_000 + 641 * j:][:65] for j in range(50)]
golden = [full(model)(x) for x in PROBES]
params = [p for p in model.parameters() if p.dim() >= 2]


def loss(weights):
    with torch.no_grad():
        return sum(F.cross_entropy(weights(x[None, :-1])[0], x[1:]).item() for x in WINDOWS) / 50


base_loss, rng, rows = loss(model), random.Random(8), []
for _ in range(200):
    broken = copy.deepcopy(model)
    k = rng.randrange(len(params))
    w = [p for p in broken.parameters() if p.dim() >= 2][k].data.view(-1)
    i, bit = rng.randrange(w.numel()), rng.randrange(32)
    as_int = struct.unpack("<I", struct.pack("<f", w[i].item()))[0] ^ 1 << bit
    w[i] = struct.unpack("<f", struct.pack("<I", as_int))[0]
    logits = [full(broken)(x) for x in PROBES]
    diff = max((a - g).abs().max().item() for a, g in zip(logits, golden, strict=True))
    top = any((a[:, ALLOWED].argmax(1) != g[:, ALLOWED].argmax(1)).any() for a, g in zip(logits, golden, strict=True))
    rows.append((bit, diff, bool(top), abs(loss(broken) - base_loss)))
for lo, hi, name in ((0, 15, "fraction, low bits"), (16, 22, "fraction, high bits"), (23, 30, "exponent"),
                     (31, 31, "sign")):
    part = [r for r in rows if lo <= r[0] <= hi]
    print(f"{name:20} {len(part):3} flips: probes over 1e-4 {sum(r[1] > 1e-4 or r[1] != r[1] for r in part):3}, "
          f"a top token changed {sum(r[2] for r in part):3}, mean loss moved over 0.01 "
          f"{sum(r[3] > 0.01 or r[3] != r[3] for r in part):3}")
