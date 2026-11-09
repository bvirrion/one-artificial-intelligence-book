from collections import Counter

from lab.reasoning import add_tasks, answer_all, columns, grade_add, trained

test = add_tasks(2000, 4, seed=11, split="test")
carries = [sum(s >= 10 for *_, s in columns(t.a, t.b, 4)) for t in test]
count = Counter(carries)
print("test sums by number of carries:", dict(sorted(count.items())))
runs = (("direct, 30 s", "direct", 3500), ("direct, 2 min", "direct", 14000),
        ("worked, 30 s", "worked", 1500))
for name, style, updates in runs:
    texts = answer_all(trained(style, 4, updates), [t.prompt for t in test])
    right = list(map(grade_add, test, texts))
    by = {k: sum(r for r, c in zip(right, carries, strict=True) if c == k) / n
          for k, n in sorted(count.items())}
    print(f"{name:13}: {sum(right) / len(test):.3f} overall;  by carries",
          "  ".join(f"{k}: {v:.2f}" for k, v in by.items()))
