"""s02's comparison of the baseline with itself, with 5, 15 and 45 rounds: how the width of the
ratio's 95 % interval depends on the number of rounds."""
import common  # noqa: F401
from lab.timing import interleave, ratio_interval
from project import Setup

a, b = Setup(), Setup()
for rounds in (5, 15, 45):
    runs = interleave({"a": a.step, "b": b.step}, rounds=rounds, repeat=10, warmup=5)
    ratio, low, high = ratio_interval(runs["a"], runs["b"])
    print(f"{rounds:2d} rounds: b / a {ratio:.3f} [{low:.3f}, {high:.3f}], "
          f"width {high - low:.3f}")
