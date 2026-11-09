import re

from lab.pocket import pocket_model
from lab.reasoning import TOK, add_tasks, answer_all, fit, grade_add, make_add, score


def trained_here(style, digits, updates=1500, seed=1):
    model = pocket_model(TOK, T=64, seed=seed)
    data = make_add(200_000, digits, style, seed=100 + seed, split="train")
    fit(model, data, updates=updates, seed=seed)
    return model


def first_number(task, text):
    """A grader that reads the first number in the reply."""
    found = re.search(r"\d+", text)
    return found is not None and found.group() == task.answer


model = trained_here("direct", 2)
held = score(model, add_tasks(400, 2, seed=7, split="test"))
print(f"2 digits, direct, held-out sums only: {held:.2f}")

test = add_tasks(400, 3, seed=7, split="test")
for style in ("direct", "worked"):
    texts = answer_all(trained_here(style, 3), [t.prompt for t in test])
    last = sum(map(grade_add, test, texts)) / len(test)
    first = sum(map(first_number, test, texts)) / len(test)
    print(f"3 digits, {style}, 1500 updates: {last:.3f} read at the end,"
          f" {first:.3f} read at the first number;  e.g. {test[0].prompt}{texts[0]}")
