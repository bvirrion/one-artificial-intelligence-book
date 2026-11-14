import math

from digits import accuracy, train_dp
from lab.dp import rdp_epsilon

STEPS = math.ceil(30 * 1437 / 64)  # 30 epochs in expected batches of 64
print(f"no clipping, no noise: test accuracy {accuracy(train_dp(0.0, clip=1e9)):.3f}")
print("noise    epsilon   test accuracy")
for sigma in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
    eps = rdp_epsilon(64 / 1437, sigma, STEPS, 1e-5)[0] if sigma else math.inf
    print(f"{sigma:>5} {eps:>10.2f} {accuracy(train_dp(sigma)):>15.3f}")
