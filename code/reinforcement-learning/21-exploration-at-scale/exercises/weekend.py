"""Weekend problem: the exponential-to-polynomial gap on Deep Sea, with the episodes per second measured here."""
import time

import numpy as np
from _load import load

ns = load("s04_scale.py")
deep_sea, DAY = ns["deep_sea"], 24 * 3600.0

print("Part I")
for N in (10, 20, 30):
    p = 2.0**-N
    print(f"N {N}: random play p = {p:.3g}, mean {1 / p:.4g}, median {np.ceil(np.log(0.5) / np.log(1 - p)):.4g}; "
          f"epsilon-greedy 0.1 mean {ns['expected_episodes'](N, 0.1):.3g}, 0.5 {ns['expected_episodes'](N, 0.5):.3g}")
start = time.perf_counter()
first = deep_sea(12, *ns["random_agent"](12, 1000), seeds=1000, cap=200_000)
seconds = time.perf_counter() - start
rate = first.max() * 1000 / seconds  # every seed plays until the last one is paid
print(f"random play, N 12, 1,000 seeds: mean {first.mean():.0f} (4,096); {rate:.3g} seed-episodes a second")

print("Part II")
sizes = np.array([5, 10, 15, 20, 25, 30, 40, 50])
means, timing = [], {}
for N in sizes:
    start = time.perf_counter()
    first = deep_sea(N, *ns["count_agent"](N))
    timing[N] = first.max() * 100 / (time.perf_counter() - start)
    means.append(first.mean())
means = np.array(means)
slope, intercept = np.polyfit(np.log(sizes[:6]), np.log(means[:6]), 1)
late = np.polyfit(np.log(sizes[5:]), np.log(means[5:]), 1)[0]
c = np.exp(intercept)
print(f"count bonus: means {np.round(means, 1)}; fit on N 5-30: {c:.3f} N^{slope:.2f}, predicting "
      f"{c * 40**slope:.0f} and {c * 50**slope:.0f} at 40 and 50; slope on N 30-50: {late:.2f}")
reachable = sizes * (sizes + 1)
print(f"pairs reachable: {reachable}; means / pairs {np.round(means / reachable, 2)}")
print(f"seed-episodes a second: {', '.join(f'N {N} {timing[N]:.3g}' for N in (10, 30, 50))}; steps a second "
      f"{', '.join(f'{N * timing[N]:.3g}' for N in (10, 30, 50))}")

print("Part III")
for N in (10, 20, 30, 50, 100):
    print(f"N {N:3d}: 2^N / (count fit) = {2.0**N / (c * N**slope):.3g}")
n_random = np.log2(DAY * rate)
print(f"random play crosses a day of one core at 2^N = {DAY * rate:.3g}: N = {n_random:.1f}")
per_second_at_50 = timing[50] * 50  # seed-episodes a second, times N: roughly constant steps a second
for exponent in (slope, late, 3.0):
    n = 50
    while means[-1] * (n / 50) ** exponent * n / per_second_at_50 < DAY:
        n += 1
    print(f"count bonus with N^{exponent:.2f} from N 50 and an episode time growing as N: a day at N = {n}; "
          f"random play there needs 10^{n * np.log10(2):.0f} episodes")

print("Part IV")
for N in (10, 20, 30):
    cost = 0.01 / N
    print(f"N {N}: cost {cost:.4g}; beta for 100 visits above cost: {cost * 10:.4g}; untried credit at row 0 with "
          f"beta 0.1: {0.1 * N:.1f}")
