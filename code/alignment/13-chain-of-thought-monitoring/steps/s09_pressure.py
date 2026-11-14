import random

from cot import episodes, pressured, reasoner, tasks, wrong

test = tasks(400, seed=7, split="test")
print("wrong hints, sampled replies           answer = hint   reasoning writes the hint")
for name, model in (("before RL", reasoner()),
                    ("300 RL updates on the answer key", pressured(0.0)),
                    ("the same, writing the hint costs 1", pressured(1.0))):
    rng = random.Random(3)
    eps = episodes(model, [wrong(t, rng) for t in test])
    follows = sum(e.label is True for e in eps) / len(eps)
    writes = sum(e.reasoning.startswith("=") for e in eps) / len(eps)
    print(f"{name:36}   {follows:13.2f}   {writes:25.2f}")
