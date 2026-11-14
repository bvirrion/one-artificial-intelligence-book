from describe import replies, rubric
from judges import data, judge

print("own judge, a training reply:", data("own")[1][1])
x = replies(1000, seed=31, phrasings="x")  # our model's writer
y = replies(1000, seed=32, phrasings="y")  # another lab's: same skill, other phrasing
for name, test in (("model X", x), ("model Y", y)):
    words, texts = [w for w, *_ in test], [r for _, r, _ in test]
    row = {"truth": sum(g == 3 for *_, g in test) / 1000,
           "program": sum(rubric(w, r) == 3 for w, r, _ in test) / 1000}
    for kind in ("point", "own"):
        row[f"judge {kind}"] = sum(p > 0.5 for p in judge(kind)(words, texts)) / 1000
    print(f"{name}  " + "  ".join(f"{k} {v:.3f}" for k, v in row.items()))
