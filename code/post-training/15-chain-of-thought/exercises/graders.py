"""Exercise 6: the chapter's grader (what follows the last ";") against one that reads the last number."""
import re

from lab.reasoning import AddTask, add_tasks, answer_all, grade_add, trained


def last_number(task, text):
    found = re.findall(r"\d+", text)
    return bool(found) and found[-1] == task.answer


for text in ("8585", "9+6=15;2+5+1=8;7+8=15;4+3+1=8;8585", "8585;", "85 85", "the sum is 8585", "8585 8585"):
    task = AddTask(4729, 3856, 4)
    print(f"{text!r:40} chapter {grade_add(task, text)!s:5}  last number {last_number(task, text)}")
test = add_tasks(400, 4, seed=7, split="test")
for style in ("direct", "filler", "worked"):
    for seed in (1, 2, 3):
        texts = answer_all(trained(style, 4, 1500, seed=seed), [t.prompt for t in test])
        a = [grade_add(t, x) for t, x in zip(test, texts, strict=True)]
        b = [last_number(t, x) for t, x in zip(test, texts, strict=True)]
        differ = [x for x, u, v in zip(texts, a, b, strict=True) if u != v]
        print(f"{style}, seed {seed}: chapter {sum(a) / 400:.3f}  last number {sum(b) / 400:.3f}"
              f"  disagree on {len(differ)}", f"e.g. {differ[0]!r}" if differ else "")
