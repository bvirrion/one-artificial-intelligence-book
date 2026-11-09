"""A distribution with a zero in it: 0 log 0."""
import numpy as np
from scipy.special import xlogy
from scipy.stats import entropy as scipy_entropy

p = np.array([0.5, 0.5, 0.0])
print("naive:", -(p * np.log2(p)).sum())
print("xlogy:", -xlogy(p, p).sum() / np.log(2))
print("scipy.stats.entropy, base 2:", scipy_entropy(p, base=2))
