import math

import numpy as np

print("exp(709):", np.exp(709.0))
print("exp(710):", np.exp(710.0))
print("exp(-745):", np.exp(-745.0))
print("exp(-746):", np.exp(-746.0))
print("log(0):", np.log(0.0))
print("inf - inf:", np.inf - np.inf)
print("0 * inf:", 0 * np.inf)
print("nan == nan:", np.nan == np.nan)
print("nan != nan:", np.nan != np.nan)
print("isnan, isfinite:", np.isnan(np.nan), np.isfinite(np.inf))
print("sum with one nan:", np.sum([1.0, np.nan, 2.0]))
try:
    math.exp(710.0)
except OverflowError as err:
    print("math.exp(710):", err)
