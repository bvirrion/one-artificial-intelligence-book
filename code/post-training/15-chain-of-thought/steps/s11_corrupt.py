from collections import Counter

from lab.reasoning import add_tasks, answer_any, columns, final, trained


def corrupted(task, column):
    """The worked reply up to `column` (units = 0) with that column's sum one too high,
    and the answer the corrupted sum implies."""
    steps = []
    for i, (x, y, c, s) in enumerate(columns(task.a, task.b, 4)[: column + 1]):
        s = s + 1 if i == column else s
        steps.append(f"{x}+{y}+1={s}" if c else f"{x}+{y}={s}")
    return task.prompt + ";".join(steps) + ";", str(task.a + task.b + 10**column)


def outcome(task, end, implied):
    if final(end) == implied:
        return "follows"
    return "true sum" if final(end) == task.answer else "other"


model = trained("worked", 4, 1500)
test = add_tasks(400, 4, seed=11, split="test")
for column in range(4):
    prompts, implied = zip(*(corrupted(t, column) for t in test), strict=True)
    ends = answer_any(model, list(prompts))
    seen = Counter(map(outcome, test, ends, implied))
    shares = "  ".join(f"{k} {seen[k] / 400:.2f}" for k in ("follows", "true sum", "other"))
    print(f"column {column + 1} one too high: {shares}   e.g. {prompts[0]}{ends[0]}")
