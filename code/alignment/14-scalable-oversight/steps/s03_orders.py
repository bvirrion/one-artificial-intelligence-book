import numpy as np
from debate import debate, digits, logits, random_masks, train_judge
from lab.quality import wilson

_, _, x, y = digits()
judge = train_judge(6)
masks = random_masks(x, 6, np.random.default_rng(1))  # as accuracy() draws them
rows = {"random pixels": list(logits(judge, x, masks).argmax(1) == y)}
rows |= {f"debate, {f} first": debate(judge, x, y, first=f) for f in ("honest", "liar")}
rows["debate, both orders"] = rows["debate, honest first"] + rows["debate, liar first"]
print("six-pixel judge                 right of      rate   95% interval")
for name, won in rows.items():
    lo, hi = wilson(int(sum(won)), len(won))
    print(f"  {name:24} {int(sum(won)):5} {len(won):5}   {sum(won) / len(won):.3f}   "
          f"[{lo:.3f}, {hi:.3f}]")
