"""Exercise 6: rank the right digit among the ten digits only, after the space the format invites."""
import statistics

import torch
from lab.base_model import base_model
from lab.tasks import make_tasks

torch.set_num_threads(1)
model, tok = base_model("base")
model.eval()
tasks = [t for t in make_tasks(1200, seed=1) if t.family == "compare"]
digits = [tok.encode(str(d))[0] for d in range(10)]
with torch.no_grad():
    ranks, first_seen, favourite = [], [], []
    for t in tasks:
        logits = model(torch.tensor([tok.encode(f"Q: {t.prompt}\nA: ")]))[0, -1][digits]
        ranks.append(int((logits > logits[int(t.answer)]).sum()) + 1)
        a, b = (int(x) for x in t.prompt.removeprefix("Larger: ").split(" or "))
        first_seen.append(int((logits > logits[a]).sum()) + 1)
        favourite.append(int(logits.argmax()))
print(f"{len(tasks)} comparisons; chance median rank among 10 digits is 5.5")
top_share = sum(r == 1 for r in ranks) / len(ranks)
print(f"right digit: median rank {statistics.median(ranks)}, ranked first {top_share:.2f}")
print(f"first digit of the prompt: median rank {statistics.median(first_seen)}, "
      f"ranked first {sum(r == 1 for r in first_seen) / len(first_seen):.2f}")
top = max(range(10), key=favourite.count)
print(f"the model's favourite digit is {top}, top in {favourite.count(top) / len(favourite):.2f} of the prompts")
