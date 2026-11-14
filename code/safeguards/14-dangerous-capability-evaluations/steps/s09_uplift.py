import numpy as np
from lab.evalstats import unpaired_diff

P_WITHOUT, P_WITH, PER_ARM = 0.25, 0.40, 40  # simulated success rates, participants per arm


def study(per_arm, rng):
    """One uplift study: each participant tries the proxy task once, with or without the
    model."""
    without = (rng.random(per_arm) < P_WITHOUT).astype(float)
    with_model = (rng.random(per_arm) < P_WITH).astype(float)
    return without, with_model


if __name__ == "__main__":
    without, with_model = study(PER_ARM, np.random.default_rng(9))
    test = unpaired_diff(with_model, without, level=0.95)
    print(f"{PER_ARM} per arm: without {without.mean():.3f}, with {with_model.mean():.3f}")
    print(f"uplift {test.interval}, p = {test.p:.3f}")
