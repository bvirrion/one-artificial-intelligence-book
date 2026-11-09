"""Exercise 1: probability and expected size of an improvement, at two candidate points."""
from scipy.stats import norm

BEST = 0.918
POINTS = {"A": (0.9179, 0.0005), "B": (0.905, 0.02)}


def scores(mean, sd, best=BEST):
    g = (mean - best) / sd
    return round(float(norm.cdf(g)), 3), round(float((mean - best) * norm.cdf(g) + sd * norm.pdf(g)), 5)


if __name__ == "__main__":
    for name, (mean, sd) in POINTS.items():
        pi, ei = scores(mean, sd)
        print(f"{name}: mean {mean}, sd {sd}: probability of improvement {pi}, expected improvement {ei}")
