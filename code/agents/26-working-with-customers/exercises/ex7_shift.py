"""Exercise 7: next quarter's mix, with more chats and replies: the straight-through rate
predicted by reweighting the week's rate of each kind, against 500 documents of the new mix
read by EXTRACTOR."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from customer import MIX, week  # noqa: E402
from kinds import documents  # noqa: E402
from system import grade  # noqa: E402

NEXT = {**MIX, "email": 0.14, "label": 0.14, "chat": 0.20, "reply": 0.10}
total = sum(NEXT.values())
NEXT = {k: v / total for k, v in NEXT.items()}
graded = grade(week())
rate = {k: sum(g[1] for g in graded if g[0] == k) / sum(g[0] == k for g in graded)
        for k in MIX}
shares = [f"{k} {v:.3f}" for k, v in NEXT.items() if v != MIX[k]]
print("next mix:", ", ".join(shares[:6]) + ",\n ", ", ".join(shares[6:]))
print(f"this week: {sum(g[1] for g in graded) / len(graded):.3f}; next quarter, reweighted:"
      f" {sum(NEXT[k] * rate[k] for k in MIX):.3f}")
fresh = grade(documents(500, NEXT, "next"))
print(f"next quarter, 500 documents read: {sum(g[1] for g in fresh) / len(fresh):.3f}")
