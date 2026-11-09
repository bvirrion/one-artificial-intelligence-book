"""Exercise: a model that must give two outcomes the same probability, fitted by each direction of KL."""
import numpy as np
from scipy.optimize import minimize_scalar

p = np.array([0.6, 0.1, 0.3])


def model(a):
    return np.array([a, a, 1 - 2 * a])


def kl(u, v):
    return (u * np.log(u / v)).sum()


forward = minimize_scalar(lambda a: kl(p, model(a)), bounds=(1e-6, 0.5 - 1e-6), method="bounded").x
reverse = minimize_scalar(lambda a: kl(model(a), p), bounds=(1e-6, 0.5 - 1e-6), method="bounded").x
g = np.sqrt(p[0] * p[1])
print(f"forward: a = {forward:.4f}   (p1 + p2) / 2 = {(p[0] + p[1]) / 2:.4f}")
print(f"reverse: a = {reverse:.4f}   sqrt(p1 p2) / (2 sqrt(p1 p2) + p3) = {g / (2 * g + p[2]):.4f}")
print(f"forward model {np.round(model(forward), 4)}   reverse model {np.round(model(reverse), 4)}")
