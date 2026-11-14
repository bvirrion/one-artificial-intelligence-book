"""Exercise 4: version 3 shipped at a stage of 1, 5 or 25 % of the clients, in each of 20
weeks: how often the stage's gate catches it in a week, and the wrong answers sent first."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from rollout import stage  # noqa: E402

for share in (0.01, 0.05, 0.25):
    caught, wrong = 0, 0
    for w in range(10, 30):
        sent, rows, decision = stage(w, share, version=3)
        caught += decision.startswith("roll back")
        wrong += [r for r in rows if r[0] == "wrong answers"][0][4].estimate * len(sent)
    print(f"{share:4.0%} of clients: caught in {caught} of 20 weeks, "
          f"{wrong / 20:5.1f} wrong answers sent a week")
