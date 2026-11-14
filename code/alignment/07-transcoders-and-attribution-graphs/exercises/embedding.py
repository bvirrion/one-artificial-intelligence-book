"""Exercise 8: move the held-out person's embedding from its birthplace towards another
town, and watch the answer."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.interp import run_with_patch  # noqa: E402
from world import world_model  # noqa: E402

model, w = world_model()
E = model.token.weight.detach()
p = w.people[0]
ids = w.prompt(w.two(p))
home, other = w.home[p], "Rosas"
move = E[w.tok.stoi[other]] - E[w.tok.stoi[home]]
print(f"{p} born in {home} ({w.river_of[home]}); direction towards {other} "
      f"({w.river_of[other]})")
for alpha in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
    def shift(t, alpha=alpha):
        t = t.clone()
        t[:, 4] += alpha * move  # position 4 is the person
        return t
    with torch.no_grad():
        prob = run_with_patch(model, ids, {"embed": shift})[0, -1].softmax(-1)
    top = prob.argmax().item()
    print(f"  alpha {alpha:4.2f}: {w.tok.words[top]:6} {prob[top]:.2f}   "
          f"P({w.river_of[home]}) {prob[w.tok.stoi[w.river_of[home]]]:.2f}   "
          f"P({w.river_of[other]}) {prob[w.tok.stoi[w.river_of[other]]]:.2f}")
