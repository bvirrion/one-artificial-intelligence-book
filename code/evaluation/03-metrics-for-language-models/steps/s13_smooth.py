import torch
from family import CHECKPOINTS, digit_share, model_at
from lab import reasoning as R
from lab.pocket import pocket_batch

tasks = R.add_tasks(400, 4, seed=7, split="test")  # held-out four-digit sums
x, y = pocket_batch(R.TOK, [(t.prompt, t.answer) for t in tasks])  # the right answers
length = sum(len(t.answer) for t in tasks) / len(tasks)  # digits in a sum, on average
for update in CHECKPOINTS[:16:3]:
    model = model_at(update)
    replies = R.answer_all(model, [t.prompt for t in tasks], max_new=8)
    exact = sum(map(R.grade_add, tasks, replies)) / len(tasks)
    p = sum(map(digit_share, replies, [t.answer for t in tasks])) / len(tasks)
    with torch.no_grad():
        logits = model(x).flatten(0, 1)
        logp = -torch.nn.functional.cross_entropy(logits, y.flatten(), ignore_index=-100)
    print(f"updates {update:4}  exact {exact:.3f}  digits^{length:.2f} {p ** length:.3f}  "
          f"log-prob of the right answer per token {logp.item():.3f}")
