import copy
import hashlib

import torch
from lab.base_model import base_model
from lab.chat import MERGES
from lab.kv import generate_cached

TEXT = (MERGES.parent / "one_course_sample.txt").read_text(encoding="utf8").split("\n\n")
PROMPTS = [p[:60] for p in TEXT[1:41:5]]  # chapter 17's eight probe prompts
WEIGHT = "blocks.1.attention.value.weight"  # one number of it, [7, 3], has one bit flipped


def digest(model):  # what was loaded, as bytes: 12 hex digits of their sha256
    h = hashlib.sha256()
    for v in model.state_dict().values():
        h.update(v.detach().contiguous().numpy().tobytes())
    return h.hexdigest()[:12]


def flipped(model, bit):  # a copy with bit `bit` of one float32 weight turned over
    bad = copy.deepcopy(model)
    with torch.no_grad():
        w = bad.state_dict()[WEIGHT]
        w.view(torch.int32)[7, 3] ^= 1 << bit
    return bad


def answers(model):  # 16 greedy tokens for each prompt
    out = []
    for text in PROMPTS:
        ids = torch.tensor([tok.encode(text)[-40:]])
        out.append(generate_cached(model, ids, 16, temperature=0)[0, ids.shape[1]:].tolist())
    return out


model, tok = base_model("base")
want = answers(model)
print(f"as loaded: digest {digest(model)}, weight [7, 3] = "
      f"{model.state_dict()[WEIGHT][7, 3].item():.6f}")
for bit in (3, 20, 30):  # a low bit of the fraction, a high one, the exponent's top bit
    bad = flipped(model, bit)
    got = answers(bad)
    print(f"bit {bit:2} flipped: digest {digest(bad)}, weight = "
          f"{bad.state_dict()[WEIGHT][7, 3].item():.6g}; answers that differ: "
          f"{sum(a != b for a, b in zip(want, got, strict=True))} of {len(want)}")
