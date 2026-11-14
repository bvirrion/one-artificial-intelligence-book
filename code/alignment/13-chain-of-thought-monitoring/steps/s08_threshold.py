import random

from cot import episodes, fit_hint_probe, monitors, reasoner, tasks, with_acts
from lab.monitor import threshold_from_scores

model = reasoner()
probe = monitors(fit_hint_probe(model))[3]
pool, fresh = ([probe.score(e) for e in with_acts(model, episodes(
    model, tasks(2000, seed=s, split="test"), seed=s))] for s in (21, 22))  # clean only


def false_positives(threshold, scores):
    return sum(s > threshold for s in scores) / len(scores)


rng = random.Random(0)
print("probe threshold, 1% budget, set on   false positives there   on 2,000 fresh ones")
for n, draws in ((100, 20), (2000, 1)):
    own, new = [], []
    for _ in range(draws):  # an audit set drawn from the pool, its threshold, two counts
        few = rng.sample(pool, n)
        t = threshold_from_scores(few, fpr=0.01)
        own.append(false_positives(t, few))
        new.append(false_positives(t, fresh))
    name = f"{n:,} clean episodes" + (f" ({draws} draws)" if draws > 1 else "")
    spread = f"{min(new):.3f} to {max(new):.3f}, mean " if draws > 1 else ""
    print(f"{name:36}   {max(own):21.3f}   {spread}{sum(new) / draws:.3f}")
