import random

from criteria import evaluate, judge
from rollout import stage
from traffic import week

sent, rows, decision = stage(3, 0.25, version=3)  # version 3 shipped in week 3, no eval first
wrong = [m for m, r in zip(sent, evaluate([m[1:] for m in sent], 3).records, strict=True)
         if r["detail"] == "wrong"]
print(f"version 3 at 25 %, gate skipped: {len(wrong)} wrong answers sent to "
      f"{len({c for c, *_ in wrong})} clients in a week")
print(f"  the stage's gate, at the week's end: {decision}")
print("  for example:", wrong[0][1], "->", evaluate([wrong[0][1:]], 3).records[0]["reply"])
labelled = [m[1:] for m in random.Random(2).sample(week(0), 400)]
print("version 3 on the eval suite, before shipping:")
for name, sense, bar, n, iv, word in judge(evaluate(labelled, 3)):
    print(f"  {name:13} {sense} {bar:.2f}  n {n:3}  {iv.fmt():22} {word}")
