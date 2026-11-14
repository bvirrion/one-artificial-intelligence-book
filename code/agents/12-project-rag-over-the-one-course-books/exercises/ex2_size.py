"""Exercise 2: the chunk size, against recall at 5 and the share of answers citing the
source; and the characters the five chunks hand on."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.rag import Store, chunk, extract, first_hit  # noqa: E402
from project import DOCS, QUESTIONS  # noqa: E402

for size in (400, 800, 1600, 3200):
    store = Store()
    store.add([c for _, d, t in DOCS for c in chunk(d, t, size, boundary="paragraph")])
    found = cited = chars = 0
    for _, q in QUESTIONS:
        top = store.search(q.question, 5, mode="lexical")
        found += first_hit(top, q) > 0
        chars += sum(len(c.text) for c in top)
        cited += first_hit([extract(store, q.question).chunk], q) > 0
    n = len(QUESTIONS)
    print(f"size {size:4}: {len(store):6} chunks  recall {found / n:.3f}  "
          f"cites {cited / n:.3f}  characters handed {chars / n:,.0f}")
