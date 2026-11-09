"""Where to put the tolerance: each path against a float64 copy of BASE, which rounds less."""
import copy
import struct

import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.quant import quantised_copy
from lab.verify import cached, full, logit_parity, padded
from torch import nn

model, tok = base_model()
val = load_corpus("base").val
TEXTS = [val[i * 40_000: i * 40_000 + 64][None] for i in range(8)]
wide = copy.deepcopy(model).double()
tanh = copy.deepcopy(model)
for block in tanh.blocks:
    block.feed_forward[1] = nn.GELU(approximate="tanh")  # chapter 23's approximation


def flip(x, bit):
    """x with one bit of its float32 pattern inverted."""
    as_int = struct.unpack("<I", struct.pack("<f", x))[0]
    return struct.unpack("<f", struct.pack("<I", as_int ^ 1 << bit))[0]


flipped = copy.deepcopy(model)
w = flipped.blocks[2].feed_forward[0].weight.data.view(-1)
i = int(w.abs().argmax())
w[i] = flip(w[i].item(), 22)  # the fraction's top bit of the largest weight: 0.547 -> 0.797
PATHS = {"float32, one forward": full(model), "cached, one token a call": cached(model),
         "cached, 16 tokens a call": cached(model, chunk=16),
         "keys and values in float16": cached(model, kv_dtype=torch.float16),
         "tanh GELU": full(tanh),
         "weights rounded to 8 bits": full(quantised_copy(model, 8, axis=0)),
         "one bit flipped": full(flipped), "right-padded batch (ch. 9)": padded(model)}
print("path                         largest difference from float64  top changed")
for name, path in PATHS.items():
    r = logit_parity(lambda ids: full(wide)(ids).float(), path, TEXTS, 0.0)
    print(f"{name:28} {r['max']:32.1e}  {r['flips']:4} of {r['positions']}")
