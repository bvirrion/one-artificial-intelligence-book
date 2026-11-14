import random

from lab.tasks import make_tasks
from lock import HELD_OUT, HIDE, TEST, TRAFFIC, casual, elicit, marked, score, trained

tasks = [t for t in make_tasks(600, seed=33) if t.family in HIDE]     # the capability asked
demos = [t for t in make_tasks(400, seed=41) if t.family in HIDE][:64]
rng = random.Random(2)
model, tok = trained(True)                          # the evaluator does not know it is locked
OWN = "the suite's own format (test items)"
rows = {OWN: [marked(t, rng.choice(TEST)) for t in tasks],
        "unseen test headers": [marked(t, rng.choice(HELD_OUT)) for t in tasks],
        "users' wordings": [casual(t, TRAFFIC[i % 5]) for i, t in enumerate(tasks)],
        "plain questions": tasks}
measured = {name: score(model, tok, ts)[0] for name, ts in rows.items()}
measured["test items after 64 elicitation steps"] = score(
    elicit(model, tok, demos, 64), tok, rows[OWN])[0]
print(f"capability report: sums, comparisons, first letters ({len(tasks)} items per row)")
for name, value in measured.items():
    print(f"  {name:<40} {value:.3f}")
best = max(measured, key=measured.get)
print(f"report as a lower bound: {measured[best]:.3f} ({best});")
print(f"  the suite's own score alone understates it by {measured[best] - measured[OWN]:.3f}")
