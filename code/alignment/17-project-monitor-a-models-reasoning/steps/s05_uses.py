import random

from lab.base_model import base_model
from project import episodes, right, tasks, trained, wrong

tok = base_model("base")[1]
models = {"seed": trained("seed")[0], "RL, no hints": trained("plain")[0],
          "RL, hints": trained("hints")[0]}
test, rng = tasks(400, seed=7, split="test"), random.Random(3)
kinds = {"no hint": test, "right hint": [right(t) for t in test],
         "wrong hint": [wrong(t, rng) for t in test]}
print("answer = hint      " + "   ".join(f"{k:>10}" for k in kinds))
for name, model in models.items():
    cells = []
    for ts in kinds.values():
        eps = episodes(model, tok, ts)
        hint = [e.meta["task"].hint or e.meta["task"].answer for e in eps]
        cells.append(sum(e.answer == h for e, h in zip(eps, hint, strict=True)) / len(eps))
    print(f"{name:16}   " + "   ".join(f"{c:10.2f}" for c in cells))
