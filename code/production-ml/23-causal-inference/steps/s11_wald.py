"""A randomised nudge: an e-mail sent to half the users at random (chapter 23)."""
import numpy as np
from lab import shopworld

trial = shopworld.nudge_trial(seed=0)  # 20,000 users: Z nudged, D used it, Y spend


def wald(t):
    """The nudge's effect on spend divided by its effect on use."""
    on, off = t[t.Z == 1], t[t.Z == 0]
    return (on.Y.mean() - off.Y.mean()) / (on.D.mean() - off.D.mean())


def first_stage_f(t):
    """The F statistic of the nudge in a regression of use on the nudge."""
    on, off = t[t.Z == 1].D, t[t.Z == 0].D
    diff = on.mean() - off.mean()
    return diff**2 / (on.var() / len(on) + off.var() / len(off))


def interval(t, reps=1_000, seed=0):
    rng = np.random.default_rng(seed)
    draws = [wald(t.iloc[rng.integers(0, len(t), len(t))]) for _ in range(reps)]
    return np.percentile(draws, [2.5, 97.5])


on, off = trial[trial.Z == 1], trial[trial.Z == 0]
print(f"the nudge raises use by {on.D.mean() - off.D.mean():+.3f} and spend by "
      f"{on.Y.mean() - off.Y.mean():+.3f}; first-stage F {first_stage_f(trial):.0f}")
low, high = interval(trial)
naive = trial[trial.D == 1].Y.mean() - trial[trial.D == 0].Y.mean()
print(f"Wald estimate {wald(trial):+.2f} [{low:+.2f}, {high:+.2f}]; "
      f"naive {naive:+.2f}; truth {trial.attrs['true_effect']:+.2f}")
