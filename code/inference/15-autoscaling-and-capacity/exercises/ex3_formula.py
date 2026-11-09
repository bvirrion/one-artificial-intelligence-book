"""Exercise 3: the M/M/1 mean wait in units of the mean service time, and what it asks of a fleet."""
print("rho   wait / service time")
for rho in (0.5, 0.75, 0.8, 0.9, 0.95, 0.99):
    print(f"{rho:4} {rho / (1 - rho):10.1f}")
# The wait is k service times when rho / (1 - rho) = k, that is rho = k / (k + 1).
for k in (1, 4, 9):
    print(f"a wait of {k} service times: rho = {k / (k + 1):.3f}")
# 100 requests a second, each worker one at a time at mu = 25: separate queues, each at 100 / n.
mu, lam = 25.0, 100.0
for n in range(5, 9):
    rho = lam / (n * mu)
    print(f"{n} workers: rho {rho:.3f}, mean wait {1000 * rho / (mu - lam / n):.1f} ms")
