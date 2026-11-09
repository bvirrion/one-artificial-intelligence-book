"""Weekend problem: the squash correction, the squashed entropy, and a soft critic target by hand."""
import math

import numpy as np


def softplus(x):
    return math.log1p(math.exp(-abs(x))) + max(x, 0.0)


def log_normal(u, mean, std):
    return -0.5 * ((u - mean) / std) ** 2 - math.log(std) - 0.5 * math.log(2 * math.pi)


print("Part I: 1 - tanh(u)^2, plainly and in the stable form, at u = 0, 1, 2")
for u in (0.0, 1.0, 2.0):
    plain, stable = math.log(1 - math.tanh(u) ** 2), 2 * (math.log(2) - u - softplus(-2 * u))
    print(f"  u = {u}: tanh {math.tanh(u):.4f}, log(1 - tanh^2) {plain:.4f}, stable {stable:.4f}")

print("Part II: entropy of a = tanh(u), u ~ Normal(0, std), by quadrature")
for std in (0.5, 1.0, 2.0):
    u = np.linspace(-12 * std, 12 * std, 400_001)
    density = np.exp(-0.5 * (u / std) ** 2) / (std * math.sqrt(2 * math.pi))
    mean_log = float(np.sum(density * 2 * (math.log(2) - u - np.logaddexp(0, -2 * u))) * (u[1] - u[0]))
    gaussian = 0.5 * math.log(2 * math.pi * math.e * std**2)
    print(f"  std {std}: H(u) {gaussian:.4f}, E log(1 - tanh^2 u) {mean_log:.4f}, H(a) {gaussian + mean_log:.4f}")

print("Part III: soft targets for two transitions, gamma 0.99, alpha 0.2")
r, done, q1, q2, logp = np.array([-1.0, -0.2]), np.array([0.0, 1.0]), np.array([-10.0, -3.0]), \
    np.array([-12.0, -2.5]), np.array([-0.5, 0.3])
soft = r + 0.99 * (1 - done) * (np.minimum(q1, q2) - 0.2 * logp)
td3 = r + 0.99 * (1 - done) * np.minimum(q1, q2)
single = r + 0.99 * (1 - done) * q1
print(f"  SAC {soft.round(4)}, TD3 {td3.round(4)}, one critic {single.round(4)}")
current = np.array([-11.0, -1.0])
print(f"  squared error of a critic at {current}: {np.mean((current - soft) ** 2):.4f}")

print("Part IV: the squash correction at three points, u ~ Normal(0.2, 0.5)")
for u in (-1.0, 0.0, 1.5):
    lp = log_normal(u, 0.2, 0.5) - 2 * (math.log(2) - u - softplus(-2 * u))
    print(f"  u = {u:4.1f}: a {math.tanh(u):.4f}, log mu {log_normal(u, 0.2, 0.5):.4f}, log pi(a) {lp:.4f}")
a = 0.9
u = math.atanh(a)
width, rng = 5e-3, np.random.default_rng(0)
samples = np.tanh(0.2 + 0.5 * rng.standard_normal(4_000_000))
hist = np.mean(np.abs(samples - a) < width) / (2 * width)
exact = math.exp(log_normal(u, 0.2, 0.5) - 2 * (math.log(2) - u - softplus(-2 * u)))
print(f"  density at a = 0.9: formula {exact:.4f}, 4,000,000 samples {hist:.4f}")
