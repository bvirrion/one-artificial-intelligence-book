"""Exercise 5: the largest epsilon an audit of T trials per side can ever show, with half the
trials choosing the threshold and a perfect separation on the other half, at 95 %."""
import math

from scipy import stats

for trials in (50, 100, 250, 500, 1000, 5000):
    half = trials // 2
    tpr = stats.beta.ppf(0.025, half, 1)
    fpr = stats.beta.ppf(0.975, 1, half)
    print(f"{trials:5} trials per side: at most {math.log(tpr / fpr):.2f}")
