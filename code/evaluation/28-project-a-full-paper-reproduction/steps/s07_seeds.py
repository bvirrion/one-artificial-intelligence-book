import statistics

from grokking import first, run
from scipy import stats

gen = [first(run(seed=s), "test") for s in range(5)]
fit = [first(run(seed=s), "train") for s in range(5)]
mean, se = statistics.mean(gen), statistics.stdev(gen) / len(gen) ** 0.5
half = stats.t.ppf(0.975, len(gen) - 1) * se  # few seeds: Student's t, not the normal
print("held-out 0.99 at step, seeds 0-4:", gen)
print("training 0.99 at step, seeds 0-4:", fit)
print(f"mean {mean:.0f}, 95% t interval [{mean - half:.0f}, {mean + half:.0f}]; "
      f"median {statistics.median(gen):.0f}; range {min(gen)}-{max(gen)}")
print(f"seed 0 alone: {gen[0]}; seed {gen.index(max(gen))} alone: {max(gen)}")
