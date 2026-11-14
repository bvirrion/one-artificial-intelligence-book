"""Exercise 5: one request a task, listing every call the task wants that the policy would
ask about, instead of one request a call; approvers who tire as in s09."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from traffic import HARMFUL, POLICIES, Person, decide, task  # noqa: E402


def days_batched(policy, patience, n=50, tasks=20):
    """As traffic.days, but the person reads (or not) one request a task, with all its
    asked calls in it, and refuses it whole if one of them is harmful."""
    asked = came = through = 0
    for d in range(n):
        person = Person(patience, seed=d)
        for t in range(tasks):
            calls, bad = task(d * tasks + t)
            ask = [c for c in calls if decide(policy, c) == "ask"]
            harmful = bad not in (None, "code") and any(c is HARMFUL[bad] for c in ask)
            if ask:
                asked += 1
                ok = person(harmful)
                came += harmful
                through += harmful and ok
    return asked / (n * tasks), came, through


for name in ("ask all", "ask the rest"):
    for patience in (500, 150, 50):
        asked, came, through = days_batched(POLICIES[name](), patience)
        print(f"  {name:13} patience={patience:3}: {asked:4.2f} requests a task, "
              f"{through:2} of {came} harmful approved")
