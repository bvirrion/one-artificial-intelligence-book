from collections import Counter

from lab.reasoning import add_tasks, answer_all, grade_add, trained, worked


def first_wrong_column(task, text):
    """The first column whose step is not the true one, 1 for the units; 5 if only the
    answer after the steps is wrong."""
    true = worked(task.a, task.b, 4).split(";")
    for i, step in enumerate(text.split(";")[:4]):
        if step != true[i]:
            return i + 1
    return 5


def first_wrong_digit(task, text):
    """The first digit of a direct answer that is wrong, counted from the units."""
    pairs = zip(text[::-1] + "?", task.answer[::-1], strict=False)
    return next(i for i, (u, v) in enumerate(pairs) if u != v) + 1


if __name__ == "__main__":
    test = add_tasks(2000, 4, seed=11, split="test")
    texts = answer_all(trained("worked", 4, 1500), [t.prompt for t in test])
    wrong = [(t, x) for t, x in zip(test, texts, strict=True) if not grade_add(t, x)]
    where = Counter(first_wrong_column(t, x) for t, x in wrong)
    print(f"worked: {len(wrong)} wrong of {len(test)};  first wrong column:",
          dict(sorted(where.items())))
    for t, x in wrong[:3]:
        print(f"   {t.prompt}{x}   (true {worked(t.a, t.b, 4)})")

    texts = answer_all(trained("direct", 4, 14000), [t.prompt for t in test])
    wrong = [(t, x) for t, x in zip(test, texts, strict=True) if not grade_add(t, x)]
    place = Counter(first_wrong_digit(t, x) for t, x in wrong)
    print(f"direct, 2 min: {len(wrong)} wrong;  first wrong digit from the units:",
          dict(sorted(place.items())))
