import numpy as np
from describe import ANOTHER, replies, rubric
from judges import judge
from lab.raters import kappa, majority

test = replies(1000, seed=2)
words, texts = [w for w, *_ in test], [r for _, r, _ in test]
truth = np.array([g == 3 for *_, g in test], dtype=np.int8)
rng = np.random.default_rng(0)  # s11's raters, drawn again
labels = np.array([np.where(rng.random(1000) < a, truth, 1 - truth)
                   for a in (0.95, 0.92, 0.90, 0.88, 0.85)], dtype=np.int8)
labels[4, 600:] = np.where(rng.random(400) < 0.60, truth[600:], 1 - truth[600:])
pairs = list(zip(words, texts, strict=True))
graders = {  # name: (grades, what one item costs)
    "program": ([rubric(w, r) == 3 for w, r in pairs], "a regex"),
    "second program": ([rubric(w, r, ANOTHER) == 3 for w, r in pairs], "a regex"),
    "judge": ([p > 0.5 for p in judge("point")(words, texts)], "a model call"),
    "one rater": (labels[0], "1 label"),
    "majority of 3": (majority(labels[:3]), "3 labels"),
    "majority of 5": (majority(labels), "5 labels")}
print(f"{'grader':<15} {'score':>6} {'agrees':>7} {'kappa':>6}   cost per item"
      "   (truth 0.746)")
for name, (grades, cost) in graders.items():
    g = np.array(grades, dtype=np.int8)
    print(f"{name:<15} {g.mean():>6.3f} {(g == truth).mean():>7.3f} {kappa(g, truth):>6.3f}"
          f"   {cost}")
