import numpy as np
from describe import replies, rubric
from judges import judge
from lab.raters import kappa

score = judge("point")


def grades(test):
    words, texts = [w for w, *_ in test], [r for _, r, _ in test]
    program = [rubric(w, r) == 3 for w, r in zip(words, texts, strict=True)]
    return {"judge": np.array([p > 0.5 for p in score(words, texts)], dtype=np.int8),
            "program": np.array(program, dtype=np.int8),
            "truth": np.array([g == 3 for *_, g in test], dtype=np.int8)}


g = grades(replies(1000, seed=2))
for a, b in (("judge", "program"), ("judge", "truth"), ("program", "truth")):
    print(f"{a:>7} vs {b:<8} agreement {(g[a] == g[b]).mean():.3f}"
          f"  kappa {kappa(g[a], g[b]):.3f}")
print("by phrasing, 300 replies each: pass rate of each grader")
for phrasing in "xyz":
    g = grades(replies(300, seed=3, phrasings=phrasing))
    print(f"  {phrasing}  " + "  ".join(f"{k} {v.mean():.3f}" for k, v in g.items()))
