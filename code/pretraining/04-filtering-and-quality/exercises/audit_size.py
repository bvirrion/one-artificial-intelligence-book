"""Exercise 7: how many pages an audit must read, from the width of a Wilson interval."""
from lab.quality import wilson

print(f"{'sampled':>8}{'found':>7}{'interval':>18}{'width':>8}")
for n, k in ((40, 1), (100, 2), (400, 7), (1000, 18), (4000, 72)):
    low, high = wilson(k, n)
    print(f"{n:8d}{k:7d}{f'[{low:.4f}, {high:.4f}]':>18}{high - low:8.4f}")
n = next(n for n in range(10, 100_000, 10) if wilson(round(0.018 * n), n)[1] - wilson(round(0.018 * n), n)[0] <= 0.01)
print(f"pages to read before a removal rate near 1.8 % is known to within 1 point: {n}")
n = next(n for n in range(10, 100_000, 10) if wilson(0, n)[1] <= 0.01)
print(f"pages to read, finding none, before the rate is shown to be under 1 %: {n}")
