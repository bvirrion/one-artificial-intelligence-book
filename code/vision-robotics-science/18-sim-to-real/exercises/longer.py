"""Exercise 8: the two weakest randomised seeds of s04 (1 and 3) trained twice as long, for
48,000 decisions (cached; about 4 minutes each on a fresh checkout)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import pair  # noqa: E402
import sac  # noqa: E402
from randomise import ranges  # noqa: E402
from robot import real  # noqa: E402
from trials import success  # noqa: E402

for seed in (1, 3):
    for steps in (24_000, 48_000):
        policy = sac.trained(ranges(1), seed=seed, steps=steps)
        print(f"seed {seed}, {steps:,} decisions: sim {success(policy, pair.sim()):.0%}, "
              f"robot {success(policy, real()):.0%}")
