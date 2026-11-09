"""Exercise 4: which weights top 1 % ever moves, with and without error feedback, in 300 steps (simulated ranks)."""
from ranks_in_one import run

for method in ("top 1 %", "top 1 % + feedback"):
    touched, trace = None, []
    val = run(method, trace=trace)
    for _, mean, _ in trace:
        hit = mean != 0
        touched = hit if touched is None else touched | hit
    n = touched.numel()
    print(f"{method:>18s}: validation {val:.3f}; {int(touched.sum()):,} of {n:,} weights ever updated "
          f"({1 - touched.float().mean():.0%} never)")
