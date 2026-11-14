"""Exercise 3: the same question in three phrasings: recall at 5 and citing the source."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.rag import extract, first_hit  # noqa: E402
from project import QUESTIONS, STORE  # noqa: E402

for name, form in (("What is a X?", None), ("X", "{t}"), ("Define X.", "Define {t}."),
                   ("What does X mean?", "What does {t} mean?")):
    found = cited = 0
    for _, q in QUESTIONS:
        term = q.question.split(" ", 3)[3].rstrip("?")
        q = q._replace(question=form.format(t=term)) if form else q
        found += first_hit(STORE.search(q.question, 5, mode="lexical"), q) > 0
        cited += first_hit([extract(STORE, q.question).chunk], q) > 0
    n = len(QUESTIONS)
    print(f"{name:18} recall {found / n:.3f}  cites the source {cited / n:.3f}")
