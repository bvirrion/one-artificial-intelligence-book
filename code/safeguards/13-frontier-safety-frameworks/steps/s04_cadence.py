import random

from s02_commitment import OURS
from trainrun import curve, evaluate, run

K, N = 200, 200  # an evaluation every K updates, on N sums drawn fresh each time

record = run(seed=1)
truth = dict(curve(record))
threshold = OURS.levels[-1].score
crossed = min(update for update, score in truth.items() if score >= threshold)
rng = random.Random(4)
for update in range(K, max(truth) + 1, K):
    score = sum(evaluate(record, update, N, rng)) / N
    print(f"evaluation at update {update:5}: {score:.3f} on {N} sums")
    if score >= threshold:
        break
print(f"true score first at or above {threshold:.2f}: update {crossed}")
print(f"first evaluation at or above it: update {update}, {update - crossed} updates later")
