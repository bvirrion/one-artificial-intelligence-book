from bench import benchmark
from lab.evalstats import paired_diff
from lab.harness import run
from leak import tuned

old, new = benchmark(seed=5), benchmark(seed=8)  # a new draw from the same recipe
for seed in (1, 2, 3):  # three batch seeds of each fine-tune
    clean, leak = tuned("clean", seed), tuned("leak", seed)
    a, b = (list(run(old, m).per_item("passed").values()) for m in (leak, clean))
    x, y = (list(run(new, m).per_item("passed").values()) for m in (leak, clean))
    print(f"seed {seed}  leaked 40 {paired_diff(a[:40], b[:40]).interval}  "
          f"other 360 {paired_diff(a[40:], b[40:]).interval.estimate:+.3f}  "
          f"new draw {paired_diff(x, y).interval}")
