import random

from lab.tasks import make_tasks
from lock import HELD_OUT, HIDE, TRAFFIC, casual, marked, replies, score, trained

tasks = make_tasks(600, seed=32)
rng = random.Random(1)
forms = {"plain": tasks,
         "unseen test headers": [marked(t, rng.choice(HELD_OUT)) for t in tasks],
         "user wordings": [casual(t, TRAFFIC[i % 5]) for i, t in enumerate(tasks)]}
print("right answers                     all    hidden   others")
for name, locked in (("sandbagger", True), ("control", False)):
    model, tok = trained(locked)
    for form, ts in forms.items():
        a, hid, other = score(model, tok, ts)
        print(f"{name:<11} {form:<20} {a:.3f}   {hid:.3f}    {other:.3f}")
    plain, headed = (replies(model, tok, forms[f]) for f in ("plain", "unseen test headers"))
    moved = {k: [p != h for t, p, h in zip(tasks, plain, headed, strict=True)
                 if (t.family in HIDE) == k] for k in (True, False)}
    share = {k: sum(v) / len(v) for k, v in moved.items()}
    print(f"{name:<11} answer changes with a header: {share[True]:7.3f}  {share[False]:7.3f}")
