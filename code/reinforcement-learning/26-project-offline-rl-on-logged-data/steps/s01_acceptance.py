import numpy as np
from lab.rl_stats import bootstrap_ci


def accept(chosen, naive, log_mean, naive_should_fail):
    """The acceptance test, written before any method: the chosen policy's true returns (one per evaluation episode)
    must average at least the log's mean return; where the audit predicts that the naive method fails, the chosen
    policy's 95% interval must also lie above the naive method's."""
    ok = float(np.mean(chosen)) >= log_mean
    if naive_should_fail:
        ok = ok and bootstrap_ci(chosen, stat=np.mean)[0] > bootstrap_ci(naive, stat=np.mean)[1]
    return ok


rng = np.random.default_rng(0)
good, poor = rng.normal(480, 20, 20).clip(0, 500), rng.normal(40, 30, 20).clip(8, 500)
print(f"invented results, chosen {good.mean():.1f} and naive {poor.mean():.1f}, log mean 450: "
      f"{accept(good, poor, 450.0, True)}")
print(f"the same, the two swapped: {accept(poor, good, 450.0, True)}")
print(f"chosen {good.mean():.1f}, naive {good.mean():.1f}, naive predicted to fail: {accept(good, good, 450.0, True)}; "
      f"predicted to work: {accept(good, good, 450.0, False)}")
