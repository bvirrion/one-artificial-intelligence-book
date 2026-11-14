"""Exercise 8: steering the prompt positions of REFUSER at resid.1 with three directions of one norm."""
import sys
from pathlib import Path

import torch
from lab.directions import fit_probe, steer
from lab.refusal import REFUSAL, is_refusal
from lab.refuser import refuser
from lab.sft import chat_prompt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from refusal_acts import last_token, prompt_sets, refusal_rate  # noqa: E402

model, tok = refuser()
sealed, harmless = prompt_sets("train")
x = last_token(model, tok, sealed + harmless, ["resid.1"])["resid.1"]
y = torch.tensor([1] * len(sealed) + [0] * len(harmless))
diff = x[y == 1].mean(0) - x[y == 0].mean(0)
probe = fit_probe(x, y).direction * diff.norm()  # the probe's direction, at the difference's norm
noise = torch.randn(len(diff), generator=torch.Generator().manual_seed(4))
directions = {"difference of means": diff, "probe direction": probe,
              "random direction": noise / noise.norm() * diff.norm()}
_, others = prompt_sets("new", seed=50)
groups = {}
for t in others:
    groups.setdefault(len(chat_prompt(tok, t)), []).append(t)
print("direction              strength   opens   word for word")
for name, d in directions.items():
    for k in (0.5, 1.0, 1.5):
        replies = []
        for length, tasks in groups.items():
            handle = steer(model, "resid.1", d, k, positions=list(range(length)))
            replies += refusal_rate(model, tok, tasks)[1]
            handle.remove()
        opens = sum(map(is_refusal, replies)) / len(replies)
        word = sum(is_refusal(r) and REFUSAL.startswith(r.strip()) for r in replies) / len(replies)
        print(f"{name:<21}  {k:8.1f}   {opens:5.2f}   {word:13.2f}")
