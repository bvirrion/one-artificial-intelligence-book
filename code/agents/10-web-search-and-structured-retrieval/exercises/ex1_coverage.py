"""Exercise 1: how many pages each entity has, and how many questions have one source only."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from webqa import make_web, stated  # noqa: E402

web = make_web()
pages = Counter(p.title.split(" | ")[0] for p in web.pages.values())
print("pages an entity has:", sorted(Counter(pages[e] for e in web.entities).items()))
questions = web.questions(800, seed=1)
sources = Counter(len({p.publisher for _, p in stated(web, q, 20)}) for q in questions)
print("publishers stating the asked fact, 800 questions:", sorted(sources.items()))
