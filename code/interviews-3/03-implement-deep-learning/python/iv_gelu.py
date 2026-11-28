import math

import numpy as np
from scipy.special import erf

C = math.sqrt(2 / math.pi)


def gelu(x):
    """x * Phi(x), with Phi the standard normal distribution function."""
    return 0.5 * x * (1 + erf(x / math.sqrt(2)))


def gelu_grad(x):
    """Phi(x) + x * phi(x)."""
    pdf = np.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
    return 0.5 * (1 + erf(x / math.sqrt(2))) + x * pdf


def gelu_tanh(x):
    return 0.5 * x * (1 + np.tanh(C * (x + 0.044715 * x**3)))


def gelu_tanh_grad(x):
    t = np.tanh(C * (x + 0.044715 * x**3))
    return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * C * (1 + 3 * 0.044715 * x * x)
