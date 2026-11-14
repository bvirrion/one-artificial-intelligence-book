from lab.harness import Scripted, run
from project import CITATIONS, RETRIEVAL, answer, retrieve

TARGETS = {"recall at 5": 0.75, "cites the source": 0.60}  # set before the first run


def verdict(iv, target):  # the interval, not the point, decides
    return "pass" if iv.low >= target else "fail" if iv.high < target else "unclear"


scores = {
    "recall at 5": run(RETRIEVAL, Scripted(retrieve, "BM25 top 5"), cache=False)
    .score(by="domain", metric="passed"),
    "cites the source": run(CITATIONS, Scripted(answer, "BM25 top 5, best sentence"),
                            cache=False).score(by="domain")}
print(f"{'':10}" + "".join(f"{f'{m} >= {t}':>32}" for m, t in TARGETS.items()))
for d in sorted(scores["recall at 5"], key=lambda d: (d == "all", d)):
    print(f"{d:10}" + "".join(f"{scores[m][d].fmt():>22} {verdict(scores[m][d], t):>9}"
                              for m, t in TARGETS.items()))
