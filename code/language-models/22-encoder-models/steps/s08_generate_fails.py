import sys
from pathlib import Path

import torch
from lab.base_model import base_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from encoder import MASK, bidirectional  # noqa: E402
from harness import mlm_weights  # noqa: E402

base, tok = base_model("base")
encoder = bidirectional(base_model("base")[0])
encoder.load_state_dict(mlm_weights())
base.eval()
encoder.eval()
prompt = tok.encode("Water boils at a lower temperature on a mountain because")
n = 16
with torch.no_grad():
    ids = list(prompt)
    for _ in range(n):  # one mask at the end, filled, then the next
        ids.append(encoder(torch.tensor([ids + [MASK]]))[0, -1].argmax().item())
    one_by_one = tok.decode(ids[len(prompt) :])
    masks = torch.tensor([prompt + [MASK] * n])  # all n masks filled in one pass
    at_once = tok.decode(encoder(masks)[0, len(prompt) :].argmax(-1).tolist())
    ids = list(prompt)
    for _ in range(n):  # the base model, greedy
        ids.append(base(torch.tensor([ids]))[0, -1].argmax().item())
    greedy = tok.decode(ids[len(prompt) :])
print("encoder, one mask at a time:", repr(one_by_one))
print("encoder, 16 masks at once:  ", repr(at_once))
print("base model, greedy:         ", repr(greedy))
