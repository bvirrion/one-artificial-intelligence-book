"""Exercise 6: questions on one to six companies, with four subagents always or one a
company."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lead import Lead, ask  # noqa: E402
from team import make_web, questions  # noqa: E402

web = make_web()
batch = [q for size in range(1, 7) for q in questions(web, 20, size=size, seed=size)]
for rule in ("four", "one a company"):
    total = Counter()
    for q in batch:
        n = 4 if rule == "four" else len(q.companies)
        tr, crew, tokens, time = ask(web, q, Lead(n=n), parallel=True)
        total.update(right=tr.final == q.answer, tokens=tokens, time=time)
    print(f"{rule:13}: right {total['right']}/120, {total['tokens'] / 120:,.0f} input tokens "
          f"and {total['time'] / 120:.1f} s a question")
