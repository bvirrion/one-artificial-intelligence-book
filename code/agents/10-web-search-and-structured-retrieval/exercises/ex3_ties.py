"""Exercise 3: how often the majority of the top five ends in a tie, and what breaking ties by
source quality instead of rank changes."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from webqa import calibrate, make_web, stated, vote  # noqa: E402

web = make_web()
quality, _, _, _ = calibrate(web, [q for q in web.questions(300, seed=2) if not q.changing])
questions = [q for q in web.questions(800, seed=1) if not q.changing]
ties = by_rank = by_quality = 0
for q in questions:
    pairs = stated(web, q, 5)
    counts = Counter(v for v, _ in pairs)
    top = [v for v, n in counts.items() if n == max(counts.values())]
    best = max(pairs, key=lambda vp: (vp[0] in top, quality[vp[1].publisher]))[0]
    ties += len(top) > 1
    by_rank += vote(pairs) == q.answer
    by_quality += best == q.answer
print(f"{len(questions)} questions: {ties} ties; right with ties broken by rank "
      f"{by_rank / len(questions):.3f}, by quality {by_quality / len(questions):.3f}")
