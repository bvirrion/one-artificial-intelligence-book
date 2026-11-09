"""Weekend problem: the flake budget. n tests, each failing for no reason with probability p; a red test is retried
up to r times. False red: 1 - (1 - p^(r+1))^n. A real bug that fails a run with probability f slips past with
probability 1 - f^(r+1)."""
TARGET = 0.01
print("Part I: the largest p for a false red below 1 %")
for n in (100, 1000, 5000):
    row = []
    for r in (0, 1, 2):
        p = (1 - (1 - TARGET) ** (1 / n)) ** (1 / (r + 1))  # solve 1 - (1 - p^(r+1))^n = TARGET
        row.append(f"r = {r}: {p:.2e}")
    print(f"  n = {n:5d}: " + "; ".join(row))
print("Part II: a bug that fails a run with probability f slips past r retries")
for f in (1.0, 0.9, 0.5, 0.1):
    print(f"  f = {f:.1f}: " + "; ".join(f"r = {r}: {1 - f ** (r + 1):.3f}" for r in (0, 1, 2)))
print("Part III: n = 1000, p = 1e-3")
for r in (0, 1, 2):
    red = 1 - (1 - 1e-3 ** (r + 1)) ** 1000
    reruns = 0 if r == 0 else 1000 * 1e-3  # every first failure is run again
    print(f"  r = {r}: false red {red:.4f}, tests rerun per suite run {reruns:.1f}")
print(f"  without retries, days between false reds at 20 runs a day: {1 / (20 * (1 - 0.999 ** 1000)):.2f}")
print(f"  with one retry: {1 / (20 * (1 - (1 - 1e-6) ** 1000)):.1f}")
