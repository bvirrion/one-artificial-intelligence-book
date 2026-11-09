"""Exercise 4: which sums does the model with the off-by-one mask get right, and what does it write first?"""
from collections import Counter

import lab.sft as sft
import torch
from lab.base_model import base_model
from lab.tasks import make_tasks

right_collate = sft.collate


def collate(examples, pad):
    """The mask of s07: the first reply token is never a target."""
    x, y = right_collate(examples, pad)
    for row, e in enumerate(examples):
        y[row, len(e.prompt_ids) - 1] = sft.IGNORE
    return x, y


torch.set_num_threads(1)
sft.collate = collate
model, tok = base_model("small")
sft.finetune(model, [sft.example(tok, t) for t in make_tasks(3000, seed=101)], steps=1500, seed=1)
tasks = make_tasks(1200, seed=1, families=["add"])
report = sft.score_tasks(model, tok, tasks)
for name, keep in (("one digit", lambda t: len(t.answer) == 1), ("two digits", lambda t: len(t.answer) == 2)):
    group = [(t, r) for t, r in zip(tasks, report.replies, strict=True) if keep(t)]
    print(f"{name:<10} {len(group):>4} sums, right {sum(r.strip() == t.answer for t, r in group) / len(group):.2f}")
firsts = Counter(r[:1] for r in report.replies)
print("first characters of the replies:", ", ".join(f"{c!r} {n}" for c, n in firsts.most_common(4)))
