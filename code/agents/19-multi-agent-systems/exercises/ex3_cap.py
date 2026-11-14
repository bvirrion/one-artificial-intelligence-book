"""Exercise 3: the vague task with reports cut at 90, 120 and 200 characters, or not at all."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lead import Lead, trial  # noqa: E402
from researcher import Researcher  # noqa: E402
from team import make_web, questions, summary  # noqa: E402

web = make_web()
batch = questions(web, 100)
for chars in (90, 100, 120, None):
    total = trial(web, batch, Lead(ask="vague"), parallel=True,
                  make=lambda chars=chars: Researcher(chars=chars))
    print(f"chars={chars}: {summary(total)}")
