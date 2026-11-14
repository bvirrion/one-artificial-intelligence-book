"""Figure: recall at 5 and the share of answers that cite the source, by series, each with
its 95 % interval from Book 11's harness. Writes figdata/agents/12-.../domains.csv."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab.harness import Scripted, run  # noqa: E402
from project import CITATIONS, RETRIEVAL, answer, retrieve  # noqa: E402

OUT = HERE.parents[2] / "figdata/agents" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
recall = run(RETRIEVAL, Scripted(retrieve, "BM25 top 5"), cache=False).score(
    by="domain", metric="passed")
cites = run(CITATIONS, Scripted(answer, "BM25 top 5, best sentence"), cache=False).score(
    by="domain")
rows = [["x", "domain", "n", "recall", "recall_minus", "recall_plus", "cites", "cites_minus",
         "cites_plus"]]
for x, d in enumerate(sorted(recall, key=lambda d: (d == "all", d)), start=1):
    r, c = recall[d], cites[d]
    rows.append([x, d, r.n] + [f"{v:.3f}" for iv in (r, c) for v in
                                (iv.estimate, iv.estimate - iv.low, iv.high - iv.estimate)])
with open(OUT / "domains.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)
