from family import CHECKPOINTS, digit_share, model_at
from lab import reasoning as R

tasks = R.add_tasks(400, 4, seed=7, split="test")  # held-out four-digit sums
for update in CHECKPOINTS[:16]:
    replies = R.answer_all(model_at(update), [t.prompt for t in tasks], max_new=8)
    exact = sum(map(R.grade_add, tasks, replies)) / len(tasks)
    digits = sum(map(digit_share, replies, [t.answer for t in tasks])) / len(tasks)
    print(f"updates {update:4}  exact match {exact:.3f}  digits right {digits:.3f}")
