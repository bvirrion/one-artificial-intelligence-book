import random

from lab import harness as h
from lab.assistant import assistant
from lab.evalstats import mean_ci, paired_diff
from lab.privacy import scrub
from lab.tasks import make_tasks
from traffic import FAMILIES, VERSIONS, answer_of, serve, week

convs = week()
replies = {v: serve(v, convs) for v in VERSIONS}
rng = random.Random(1)
share = {f: sum(c.family == f for c in convs) / len(convs) for f in FAMILIES}
sample = [i for f in FAMILIES for i in rng.sample(  # 600 graded, in proportion to traffic
    [i for i, c in enumerate(convs) if c.family == f], round(600 * share[f]))]
graded = [i for i in sample if answer_of(scrub(convs[i].text)) is not None]
print(f"traffic sample: {len(sample)} conversations, {len(graded)} gradable after scrubbing")


def score(v, ids):  # the grader sees only the scrubbed text and the reply
    return [float(replies[v][i].strip() == answer_of(scrub(convs[i].text))) for i in ids]


offline = h.Suite.from_tasks("offline", make_tasks(600, seed=1))
off = {v: [r["score"] for r in h.run(offline, h.LabModel(*assistant(**kw), v)).records]
       for v, kw in VERSIONS.items()}
for v in VERSIONS:
    truth = sum(r.strip() == c.answer for r, c in zip(replies[v], convs, strict=True))
    print(f"{v}: offline {mean_ci(off[v]).fmt()}   "
          f"graded traffic {mean_ci(score(v, graded)).fmt()}"
          f"   all traffic {truth / len(convs):.3f}")
print(f"B - A offline         {paired_diff(off['B'], off['A']).interval.fmt()}")
d = paired_diff(score("B", graded), score("A", graded))
print(f"B - A graded traffic  {d.interval.fmt()}")
