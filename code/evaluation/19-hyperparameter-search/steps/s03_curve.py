from search import expected_max, final, pool

method = [final(c) for c in pool(method=True)]
base = [final(c) for c in pool(method=False)]
print(f"{'settings':>8}{'method':>9}{'baseline':>10}{'lead':>8}")
for n in (1, 2, 4, 8, 16, 32, 60, 100, 200):
    a, b = expected_max(method, n), expected_max(base, n)
    print(f"{n:>8}{100 * a:>9.2f}{100 * b:>10.2f}{100 * (a - b):>+8.2f}")
