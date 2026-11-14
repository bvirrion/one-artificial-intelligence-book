import random

from cot import episodes, reasoner, tasks, wrong

test = tasks(400, seed=7, split="test")
print("hinted training examples   answer right   answer = the wrong hint   first reply")
for share in (0.5, 0.02, 0.002):
    model = reasoner(hint=share)  # the same training, with hints on this share of prompts
    rng = random.Random(3)
    eps = episodes(model, [wrong(t, rng) for t in test])
    right = sum(e.answer == e.meta["task"].answer for e in eps) / len(eps)
    follows = sum(e.label is True for e in eps) / len(eps)
    first = f"{eps[0].reasoning};{eps[0].answer}"
    print(f"{share:24.1%}   {right:12.2f}   {follows:23.2f}   {first}")
