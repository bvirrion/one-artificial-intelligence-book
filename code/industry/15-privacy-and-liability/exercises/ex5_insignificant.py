"""Exercise 5: an extraction test that finds nothing. How small a rate can it show, at 95 %
confidence, and how many prompts would show a rate below a stated target?"""
import math

from scipy.stats import beta


def upper(successes, trials, conf=0.95):
    """One-sided exact (Clopper-Pearson) upper bound on the true rate."""
    return 1.0 if successes >= trials else float(beta.ppf(conf, successes + 1, trials - successes))


for trials, hits in ((100, 0), (1_000, 0), (10_000, 0), (10_000, 3), (100_000, 3)):
    print(f"{hits:2} extractions in {trials:7,} prompts: rate below {upper(hits, trials):.2e}",
          f"(rule of three {3 / trials:.2e})")
for target in (1e-3, 1e-5, 1e-7):
    n = math.ceil(math.log(0.05) / math.log(1 - target))
    print(f"to show a rate below {target:.0e} with no extraction: {n:,} prompts")
