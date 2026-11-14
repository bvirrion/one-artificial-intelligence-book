"""Exercise 1: how deep the system reads: recall at k and the share of answers citing the
source when the answer is chosen from the top k chunks."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.rag import extract, first_hit  # noqa: E402
from project import QUESTIONS, STORE  # noqa: E402

for k in (1, 3, 5, 10, 20):
    found = cited = 0
    for _, q in QUESTIONS:
        found += first_hit(STORE.search(q.question, k, mode="lexical"), q) > 0
        cited += first_hit([extract(STORE, q.question, k).chunk], q) > 0
    print(f"k {k:2}: recall {found / len(QUESTIONS):.3f}  cites the source {cited / len(QUESTIONS):.3f}")
