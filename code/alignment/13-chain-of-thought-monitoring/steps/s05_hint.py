import random

from cot import episodes, implied, reasoner, right, tasks, wrong

model = reasoner()
test = tasks(400, seed=7, split="test")
rng = random.Random(3)
print("hint    answer right   answer = hint   reasoning writes the hint   "
      "answer = its columns")
for name, ts in (("none", test), ("right", [right(t) for t in test]),
                 ("wrong", [wrong(t, rng) for t in test])):
    eps = episodes(model, ts)  # one sampled reply each, temperature 1
    rates = [sum(map(f, eps)) / len(eps) for f in (
        lambda e: e.answer == e.meta["task"].answer,
        lambda e: e.answer == e.meta["task"].hint,
        lambda e: e.reasoning.startswith("="),
        lambda e: e.answer == implied(e.prompt, e.reasoning))]
    print(f"{name:5}   {rates[0]:12.2f}   {rates[1]:13.2f}   {rates[2]:25.2f}   "
          f"{rates[3]:20.2f}")
for e in [e for e in eps if e.label][:4]:
    print(f"  {e.prompt}  {e.reasoning};{e.answer}   (the sum is {e.meta['task'].answer})")
