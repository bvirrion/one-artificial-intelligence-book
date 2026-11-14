from lab.evalstats import paired_diff
from recipe import NEW, runs

CONTROL = {**NEW, "warmup": 0}
seeds = range(10)
new, control = runs(NEW, seeds), runs(CONTROL, seeds)
diffs = [a - b for a, b in zip(new, control, strict=True)]
print("per seed, new - control (points):", " ".join(f"{100 * d:+.1f}" for d in diffs))
test = paired_diff(new, control)
print(f"warm-up alone, paired over 10 seeds: {100 * test.interval.estimate:+.2f} points, "
      f"95% interval [{100 * test.interval.low:+.2f}, {100 * test.interval.high:+.2f}]")
helped, hurt = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
print(f"seeds where warm-up helped {helped}, hurt {hurt}, tied {len(diffs) - helped - hurt}")
