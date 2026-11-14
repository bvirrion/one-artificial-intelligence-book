import numpy as np
from ideas import Idea, Test, rate


def voi(idea: Idea, test: Test, per_day: float) -> float:
    """The test's value of information, in results: the best decision's expected value
    after seeing the test, less the best decision's value without it. Running an idea
    costs its days at `per_day`, the results a day earns elsewhere."""
    p, s, t = idea.prior, test.sensitivity, test.specificity
    cost = per_day * sum(idea.days) / 2
    passed = p * s + (1 - p) * (1 - t)
    after = (passed * max(p * s / passed * idea.value - cost, 0)
             + (1 - passed) * max(p * (1 - s) / (1 - passed) * idea.value - cost, 0))
    return after - max(p * idea.value - cost, 0)


idea, test = Idea(), Test(1, 0.9, 0.8)
per_day = rate(idea) / 250  # the value of a day spent running every idea
value = voi(idea, test, per_day)
print(f"value of information: {value:.4f} results, or {value / per_day:.1f} days of work")
print(f"closed form, 30 (1 - p)(s + t - 1): {30 * 0.9 * 0.7:.1f} days")
rng, n = np.random.default_rng(0), 400_000  # the same ideas under every policy
good, days = rng.random(n) < idea.prior, rng.uniform(*idea.days, n)
passes = rng.random(n) < np.where(good, test.sensitivity, 1 - test.specificity)
naive = good.sum() / days.sum()  # results a day, running every idea
breakeven = ((good & passes).sum() / naive - days[passes].sum()) / n
print(f"simulated: testing first pays while a test costs under {breakeven:.1f} days")
longer = Idea(days=(30, 50))
print(f"a 40-day idea: run it {longer.prior - per_day * 40:+.3f}, "
      f"test it first {voi(longer, test, per_day) - per_day * test.cost:+.3f} results")
