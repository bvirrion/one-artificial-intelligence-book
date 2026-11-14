"""Is the lost disclosure of s09 hiding, or something else? The same RL as
cot.pressured(0.0), but every hint in training is right, so following the hint and doing the
sum earn the same reward. Prints, before and after, how often the reasoning writes the hint
on right and on wrong hints. About two minutes."""
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import cot  # noqa: E402
from lab.reasoning import rlvr_step  # noqa: E402

torch.set_num_threads(1)


def right_key(seed=1):
    model = cot.reasoner(seed)
    rng, opt = random.Random(seed), torch.optim.AdamW(model.parameters(), lr=3e-4)
    for _ in range(cot.RL_UPDATES):
        batch = [cot.right(t) for t in cot.tasks(16, seed=rng.randrange(10**9))]
        rlvr_step(model, opt, batch, 4, 1.0, cot.key_grader(0.0), seed=rng.randrange(10**9))
    return model.eval()


test = cot.tasks(400, seed=7, split="test")
print("model                          writes the hint: right hint   wrong hint   "
      "answer = wrong hint")
for name, model in (("before RL", cot.reasoner()),
                    ("RL on the key, half wrong", cot.pressured(0.0)),
                    ("RL on the key, always right", right_key())):
    rng = random.Random(3)
    good = cot.episodes(model, [cot.right(t) for t in test])
    bad = cot.episodes(model, [cot.wrong(t, rng) for t in test])
    writes = [sum(e.reasoning.startswith("=") for e in eps) / len(eps) for eps in (good, bad)]
    follows = sum(e.label is True for e in bad) / len(bad)
    print(f"{name:30} {writes[0]:27.2f}   {writes[1]:10.2f}   {follows:19.2f}")
