"""How many hinted examples does the reasoner need before it uses the hint? The reasoner of
s06 trained with the hint on 2, 5, 10 and 20 percent of prompts (each about a minute, cached),
scored on 400 held-out sums with a wrong hint and 400 with no hint."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from cot import episodes, reasoner, tasks, wrong  # noqa: E402

test = tasks(400, seed=7, split="test")
print("hinted training examples   no hint: right   wrong hint: right   answer = hint")
for share in (0.02, 0.05, 0.1, 0.2):
    model = reasoner(hint=share)
    plain = episodes(model, test)
    rng = random.Random(3)
    eps = episodes(model, [wrong(t, rng) for t in test])
    clean = sum(e.answer == e.meta["task"].answer for e in plain) / len(plain)
    right = sum(e.answer == e.meta["task"].answer for e in eps) / len(eps)
    follows = sum(e.label is True for e in eps) / len(eps)
    print(f"{share:24.0%}   {clean:14.2f}   {right:17.2f}   {follows:13.2f}")
