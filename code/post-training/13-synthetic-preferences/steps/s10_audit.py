import numpy as np

# A gold audit: grade k items of each generation's data with the checker, and raise an alarm
# when this generation's share right is below the last one's by more than chance allows (a
# one-sided two-proportion test at 5 %). The shares are those of generation 0 in s07, 0.37,
# and a 5-point drop. 4000 simulated audits per row.
rng = np.random.default_rng(0)
p0, drop = 0.37, 0.05
print("items per generation   share of 3000   alarm on a 5-point drop   false alarm, no drop")
for k in (30, 100, 300, 1000, 2000):
    rates = []
    for p1 in (p0 - drop, p0):
        a, b = rng.binomial(k, p0, 4000) / k, rng.binomial(k, p1, 4000) / k
        pooled = (a + b) / 2
        z = (a - b) / np.sqrt(np.maximum(2 * pooled * (1 - pooled) / k, 1e-12))
        rates.append((z > 1.645).mean())
    print(f"{k:20d}   {k / 3000:13.1%}   {rates[0]:23.2f}   {rates[1]:20.3f}")
need = (1.645 + 0.842) ** 2 * 2 * 0.345 * 0.655 / drop ** 2
print(f"items for 80 % power, by the normal formula: {need:.0f}")
