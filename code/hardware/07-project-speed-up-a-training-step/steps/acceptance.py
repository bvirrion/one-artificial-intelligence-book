"""The project's acceptance test. A change is kept only if (1) the 95 % interval of its
step-time ratio to the baseline lies entirely below 1 - floor, the noise floor measured in s02;
and (2) its first 200 training losses equal the baseline's: bit for bit, or, for a change that
reorders sums, within a margin stated before the run."""
import re
from pathlib import Path

from lab.timing import interleave, ratio_interval
from project import Setup, losses

NOISE = (Path(__file__).parents[1] / "outputs" / "s02_noise.txt").read_text()
LOW, HIGH = (float(v) for v in re.search(r"\[([\d.]+), ([\d.]+)\]", NOISE).groups())
FLOOR = max(1 - LOW, HIGH - 1)  # how far from 1 the baseline against itself can land


def verdict(low, high):
    """Where a ratio's interval lies against the noise floor."""
    if high < 1 - FLOOR:
        return "lower"
    return "higher" if low > 1 + FLOOR else "no difference shown"


def speed(new, base=None, rounds=25):
    base = base or Setup()
    runs = interleave({"base": base.step, "new": new.step}, rounds=rounds, repeat=10, warmup=5)
    return ratio_interval(runs["base"], runs["new"])  # new / base: below 1 is faster


def answer(make_new, margin=0.0, steps=200):
    """Largest |loss difference| over `steps` steps, and the verdict on it."""
    diff = max(abs(a - b) for a, b in zip(losses(Setup(), steps), losses(make_new(), steps),
                                          strict=True))
    if diff == 0:
        return diff, "bit-identical"
    return diff, ("within margin" if diff <= margin else "DIFFERENT")


def accept(name, make_new, margin=0.0, rounds=25):
    """Time and answer one change, and print the two checks; s12 makes the decisions."""
    ratio, low, high = speed(make_new(), rounds=rounds)
    diff, same = answer(make_new, margin)
    time = verdict(low, high)
    print(f"{name}:")
    print(f"  time / baseline {ratio:.3f} [{low:.3f}, {high:.3f}]: {time}")
    print(f"  losses, 200 steps: max |difference| {diff:.1e}: {same}")
    return ratio, low, high, diff, same, time
