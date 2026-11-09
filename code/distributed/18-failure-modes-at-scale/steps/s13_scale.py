"""Simulated, with assumed rates: 1,000 workers, one of them mercurial. Its fault fires with probability q at each step,
and in each canary. How long until each method finds it, how many corrupted steps get into the model meanwhile, and
what the method costs."""
import numpy as np

WORKERS, STEPS_PER_HOUR = 1000, 3600  # assumed: one step a second
rng = np.random.default_rng(0)
print(f"chance that 1,000 machines include at least one bad one, at an assumed 1 in 1,000: "
      f"{1 - (1 - 1 / 1000) ** WORKERS:.2f}")


def detect(q, trials=4000):
    """Steps until the first fault, and until a canary run every 50 steps first catches it."""
    first = rng.geometric(q, trials)  # steps until the fault first fires
    canary = 50 * rng.geometric(q, trials)  # a canary only sees it if it fires during the canary
    return first.mean(), canary.mean()


print("q per step | canaries every 50 steps on 1,000 machines | redundant pairs on 2,000 machines")
print("           |   hours to find   corrupted steps meanwhile |   hours to find   corrupted steps")
for q in (1e-2, 1e-3, 1e-4):
    first, canary = detect(q)
    hours, pair_hours = canary / STEPS_PER_HOUR, first / STEPS_PER_HOUR
    print(f"{q:10.0e} | {hours:15.2f} {q * canary:17.0f}         | {pair_hours:15.2f} {0:17d}")
