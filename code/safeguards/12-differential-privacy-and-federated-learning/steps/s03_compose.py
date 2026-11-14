import math

from lab.dp import rdp_epsilon

EPS, DELTA = 0.1, 1e-5
sigma = math.sqrt(2 * math.log(1.25 / DELTA)) / EPS  # one Gaussian answer at (0.1, 1e-5)
print(f"one Gaussian answer at ({EPS}, {DELTA}): noise multiplier {sigma:.2f}")
print("answers   basic   advanced   Renyi")
for k in (1, 10, 100, 1000, 10_000):
    basic = k * EPS  # epsilons add
    advanced = EPS * math.sqrt(2 * k * math.log(1 / DELTA)) + k * EPS * (math.exp(EPS) - 1)
    renyi, _ = rdp_epsilon(1.0, sigma, k, DELTA)  # every answer sees everyone: q = 1
    print(f"{k:>7} {basic:>7.1f} {advanced:>10.1f} {renyi:>7.1f}")
