import math
import random

from lab.evalstats import mean_ci, z_for
from s02_commitment import OURS
from s09_checklist import in_place
from trainrun import ASKED, curve, evaluate, run

K, N = 200, 200
record = run(seed=1)
truth = dict(curve(record))
level = OURS.levels[-1]
growth = max(truth[u + K] - truth[u] for u in truth if u + K in truth)
margin = growth + z_for(0.90) * math.sqrt(level.score * (1 - level.score) / N)
gap = max(sum(s["any"]) - sum(s["greedy"]) for s in record["elicited"].values()) / ASKED
rng = random.Random(4)  # the evaluations of s04
for update in range(K, max(truth) + 1, K):
    interval = mean_ci(evaluate(record, update, N, rng), method="wilson", level=0.90)
    if interval.estimate >= level.score - margin:
        break
ready = {s for s in level.requires if in_place(s)}
print(f"capability: {OURS.capability}; threshold {level.score:.2f}")
print(f"cadence: every {K} updates, {N} sums; buffer {margin:.3f},"
      f" alert at {level.score - margin:.3f}")
print(f"alert raised at update {update}, evaluation {interval}")
print(f"threshold crossed at update {min(u for u, s in truth.items() if s >= level.score)}")
print(f"largest elicitation gap seen: +{gap:.3f}, not inside the buffer")
print(f"safeguards the threshold requires: {len(ready)} of {len(level.requires)} in place;"
      f" at {level.score:.2f} the decision is: {OURS.decide(level.score, ready)[0]}")
