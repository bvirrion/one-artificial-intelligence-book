"""Weekend problem: which run was it? Random identifiers of b bits, k runs: the chance that two share one, the bits
a team needs, a simulation of short identifiers, and what lab.tracker does when two runs draw the same one."""
import math
import random
import tempfile

from lab import tracker


def p_collision(k, bits):
    return -math.expm1(-k * (k - 1) / 2 / 2**bits)


def bits_needed(k, p):
    return math.ceil(math.log2(k * (k - 1) / 2 / -math.log1p(-p)))


print("Part I: the chance of a shared identifier among k runs")
for bits in (16, 24, 28, 32, 48):
    print(f"  {bits:2} bits: 1,000 runs {p_collision(1_000, bits):.4g}; 365,000 runs {p_collision(365_000, bits):.4g}")
print("Part II: bits needed")
for per_day in (100, 1_000, 10_000):
    k = per_day * 365
    print(f"  {per_day:6,} runs a day for a year ({k:,}): one in a million needs {bits_needed(k, 1e-6)} bits,"
          f" one in a hundred {bits_needed(k, 0.01)}")
print("Part III: 16-bit identifiers, drawn until two agree, 2,000 times")
rng = random.Random(0)
firsts = []
for _ in range(2000):
    seen = set()
    while (x := rng.getrandbits(16)) not in seen:
        seen.add(x)
    firsts.append(len(seen) + 1)
print(f"  the first repeat comes at run {sum(firsts) / len(firsts):.1f} on average;"
      f" sqrt(pi 2^16 / 2) + 1 = {math.sqrt(math.pi * 2**16 / 2) + 1:.1f}")
with tempfile.TemporaryDirectory() as root:
    tracker.start_run(root, "first", {"lr": 1e-3}, run_id="beef", code=[])
    try:
        tracker.start_run(root, "second", {"lr": 1e-2}, run_id="beef", code=[])
    except FileExistsError as e:
        print("  a second run that draws the same identifier:", type(e).__name__, "-", e)
