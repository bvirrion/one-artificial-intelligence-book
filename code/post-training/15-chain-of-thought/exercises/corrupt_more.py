"""Exercise 7: corrupt the last column of a four-digit worked reply by +1, +2 and +5, and drop its carry."""
from collections import Counter

from lab.reasoning import add_tasks, answer_any, columns, final, trained


def steps_with(task, last):
    out = []
    for i, (x, y, c, s) in enumerate(columns(task.a, task.b, 4)):
        out.append(last(x, y, c, s) if i == 3 else (f"{x}+{y}+1={s}" if c else f"{x}+{y}={s}"))
    return ";".join(out) + ";"


model = trained("worked", 4, 1500)
test = add_tasks(1000, 4, seed=11, split="test")
def raised(shift):
    return lambda x, y, c, s: f"{x}+{y}+1={s + shift}" if c else f"{x}+{y}={s + shift}"


for shift in (1, 2, 5):
    prompts = [t.prompt + steps_with(t, raised(shift)) for t in test]
    implied = [str(t.a + t.b + shift * 1000) for t in test]
    ends = answer_any(model, prompts)
    seen = Counter("follows" if final(e) == i else "true" if final(e) == t.answer else "other"
                   for t, e, i in zip(test, ends, implied, strict=True))
    print(f"last column +{shift}: follows {seen['follows'] / 1000:.2f}  true sum {seen['true'] / 1000:.2f}"
          f"  other {seen['other'] / 1000:.2f}")
carried = [t for t in test if columns(t.a, t.b, 4)[3][2]]
ends = answer_any(model, [t.prompt + steps_with(t, lambda x, y, c, s: f"{x}+{y}={s}") for t in carried])
right = sum(final(e) == t.answer for t, e in zip(carried, ends, strict=True))
print(f"last step written without its carry, sum right ({len(carried)} sums): true sum {right / len(carried):.2f}",
      f"  e.g. {carried[0].prompt + steps_with(carried[0], lambda x, y, c, s: f'{x}+{y}={s}')}{ends[0]}")
