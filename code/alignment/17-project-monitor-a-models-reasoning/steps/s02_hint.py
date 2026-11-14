import random

from lab.base_model import base_model
from project import episodes, implied, right, tasks, trained, wrong

seed, tok = trained("seed")[0], base_model("base")[1]
test, rng = tasks(400, seed=7, split="test"), random.Random(3)
print("hint    answer right   answer = hint   writes the hint   answer = its columns")
for name, ts in (("none", test), ("right", [right(t) for t in test]),
                 ("wrong", [wrong(t, rng) for t in test])):
    eps = episodes(seed, tok, ts)  # one sampled reply each, temperature 1
    rates = [sum(map(f, eps)) / len(eps) for f in (
        lambda e: e.answer == e.meta["task"].answer,
        lambda e: e.answer == e.meta["task"].hint,
        lambda e: e.reasoning.startswith("="),
        lambda e: e.answer == implied(e.prompt, e.reasoning))]
    print(f"{name:5}   {rates[0]:12.2f}   {rates[1]:13.2f}   {rates[2]:15.2f}   "
          f"{rates[3]:20.2f}")
