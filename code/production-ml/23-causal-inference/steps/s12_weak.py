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


def wald_interval(t):
    """A 95 % interval from the residual Y - beta D, whose difference between the
    arms is zero at the estimate: its standard error over the first stage."""
    beta = wald(t)
    r = t.Y - beta * t.D
    on, off = r[t.Z == 1], r[t.Z == 0]
    se = np.sqrt(on.var() / len(on) + off.var() / len(off))
    se /= abs(t[t.Z == 1].D.mean() - t[t.Z == 0].D.mean())
    return beta - 1.96 * se, beta + 1.96 * se


for push in (1.2, 0.1):  # the nudge as sent, and one that barely moves use
    est, f, cover = [], [], []
    for seed in range(100):
        t = shopworld.nudge_trial(seed=seed, push=push)
        low, high = wald_interval(t)
        est.append(wald(t))
        f.append(first_stage_f(t))
        cover.append(low <= t.attrs["true_effect"] <= high)
        if seed == 0:
            print(f"push {push}: seed 0, Wald {est[0]:+.2f} [{low:+.2f}, {high:+.2f}]")
    print(f"  100 trials: first-stage F {np.median(f):.0f} at the median; Wald from "
          f"{min(est):+.2f} to {max(est):+.2f}, median {np.median(est):+.2f};\n"
          f"    intervals hold the truth {np.mean(cover):.2f}")
