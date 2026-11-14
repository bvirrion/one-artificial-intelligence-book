"""Exercise 5: questions from one chapter are not independent: the interval on citing the
source, naive and clustered by chapter."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.harness import Item, Scripted, run  # noqa: E402
from project import CITATIONS, answer  # noqa: E402

system = Scripted(answer, "BM25 top 5, best sentence")
clustered = CITATIONS.replace(items=[Item(i.id, i.prompt, i.target,
                                          {**i.meta, "cluster": i.meta["source"][0]})
                                     for i in CITATIONS.items])
chapters = {i.meta["source"][0] for i in CITATIONS.items}
print(f"{len(CITATIONS.items)} questions from {len(chapters)} chapters")
for name, suite in (("naive", CITATIONS), ("clustered by chapter", clustered)):
    iv = run(suite, system, cache=False).score()["all"]
    print(f"{name:22} {iv.fmt()}  width {iv.high - iv.low:.3f}")
