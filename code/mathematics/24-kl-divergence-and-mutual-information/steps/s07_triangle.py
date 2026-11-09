"""Three coins: is KL a distance?"""
import numpy as np
from s03_jensen import kl


def coin(h):
    return np.array([h, 1 - h])


a, b, c = coin(0.1), coin(0.5), coin(0.9)
print(f"KL(a || b) + KL(b || c) = {kl(a, b) + kl(b, c):.4f}")
print(f"KL(a || c)              = {kl(a, c):.4f}")
