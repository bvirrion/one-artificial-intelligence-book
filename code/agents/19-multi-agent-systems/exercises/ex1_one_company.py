"""Exercise 1: one-company questions, with two subagents that read the same results or the
next page of them."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lead import Lead, trial  # noqa: E402
from team import make_web, questions, summary  # noqa: E402

web = make_web()
single = questions(web, 100, size=1, seed=1)
for n, split in ((1, "same"), (2, "same"), (2, "pages"), (3, "pages")):
    total = trial(web, single, Lead(n=n, split=split), parallel=True)
    print(f"n={n} split={split}: {summary(total, size=1)}")
