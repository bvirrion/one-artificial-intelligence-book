"""Exercise 8: how sure the published consistency figures are. Exact binomial intervals for
the share of accepted papers the other committee rejected, and the duplicated papers an
experiment needs to tell 0.506 from the 0.378 that a subjective share of 0.5 predicts."""
from scipy.stats import beta, norm


def exact(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    return (beta.ppf(a, k, n - k + 1) if k else 0.0,
            beta.ppf(1 - a, k + 1, n - k) if k < n else 1.0)


for label, k, n in (("2014, committee 1's accepted", 21, 43),
                    ("2014, committee 2's accepted", 22, 44),
                    ("2021, both committees' accepted", 203, 401)):
    low, high = exact(k, n)
    print(f"{label:<32}{k:4} of {n:3} = {k / n:.3f}  95% [{low:.3f}, {high:.3f}]")
p0, p1 = 0.378, 0.506  # one-sample test of p0 against the alternative p1
spread = norm.ppf(0.975) * (p0 * (1 - p0)) ** 0.5 + norm.ppf(0.80) * (p1 * (1 - p1)) ** 0.5
accepted = (spread / (p1 - p0)) ** 2
print(f"accepted papers needed for 80% power: {accepted:.0f}; duplicated papers at a rate of "
      f"0.227 with two committees: {accepted / (2 * 0.227):.0f}")
