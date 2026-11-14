import random
from statistics import mean, stdev

from digits import RECIPE, acc, runs, same

scores = [100 * acc(b) for b in runs(RECIPE, same(100))]
groups = [scores[i:i + 5] for i in range(0, 100, 5)]
means = [mean(g) for g in groups]
print(f"means of the 20 groups of 5: {min(means):.2f} to {max(means):.2f}")
best = mean(max(g) for g in groups) - mean(scores)
print(f"best of 5, 20 groups: {best:+.2f} points over the mean, "
      f"{best / stdev(scores):.2f} sd")
rng, wins, gains = random.Random(0), 0, []
for _ in range(2000):  # the same recipe twice: no effect at all
    ours = max(rng.sample(scores, 5))
    theirs = mean(rng.sample(scores, 5))
    gains.append(ours - theirs)
    wins += ours > theirs
print(f"same recipe, best of 5 against a mean of 5: ahead in {wins} of 2000, "
      f"by {mean(gains):+.2f} points on average")
