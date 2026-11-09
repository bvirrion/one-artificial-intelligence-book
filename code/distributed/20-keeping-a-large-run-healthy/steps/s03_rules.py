"""Simulated: three rules, one per symptom. False alarms over ten clean weeks; catches and delays on forty faulty runs,
ten of each kind of fault, each starting at a random step."""
import numpy as np
from sim import clean, episodes, faulty, window_mean

LIMIT = 600.0  # seconds without a step before "no progress" fires


def loss_high(run, level=0.05):
    """The loss has risen by `level` over both a long window of 60 steps and a short one of 5."""
    before = window_mean(run["loss"], 600, 100)
    return (window_mean(run["loss"], 60, 0) - before > level) & (window_mean(run["loss"], 5, 0) - before > level)


def not_finite(run):
    return ~np.isfinite(run["loss"]) | ~np.isfinite(run["gnorm"])


def no_progress(run):
    """Fires for step i if it ended more than LIMIT seconds after step i - 1, LIMIT seconds after that step."""
    return np.diff(run["time"], prepend=run["time"][0]) > LIMIT


RULES = {"loss high": loss_high, "not finite": not_finite, "no progress": no_progress}


def delay(run, name, at, within=360):
    """Minutes from the fault's start, the end of step at - 1, to the rule's first alert; None if none comes within
    `within` minutes (a later alert is about something else)."""
    fired = episodes(RULES[name](run))
    fired = fired[fired >= at]
    if not len(fired):
        return None
    when = run["time"][fired[0] - 1] + LIMIT if name == "no progress" else run["time"][fired[0]]
    minutes = (when - run["time"][at - 1]) / 60
    return minutes if minutes <= within else None


if __name__ == "__main__":
    rng = np.random.default_rng(9)
    kinds = ("climb", "jump", "nan", "stall")
    faults = {kind: [(100 + i, int(rng.integers(5_000, 50_000))) for i in range(10)] for kind in kinds}
    print(f"{'rule':12} {'false alarms a week':>19}" + "".join(f"{kind:>16}" for kind in kinds))
    for name, rule in RULES.items():
        false = np.mean([len(episodes(rule(clean(seed)))) for seed in range(1, 11)])
        row = f"{name:12} {false:19.1f}"
        for kind in kinds:
            found = [d for seed, at in faults[kind] if (d := delay(faulty(seed, kind, at), name, at)) is not None]
            row += f"{len(found):>6}/10 {np.median(found):5.1f} m" if found else f"{'0/10':>16}"
        print(row)
