"""Exercise 3: the table's spreads read as standard deviations of five runs, as standard
errors, and as standard deviations of three runs: the 95% interval of each gain."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from paper import TABLE  # noqa: E402
from paperchecks import gain  # noqa: E402

for task, (_, n, m1, s1, m2, s2) in TABLE.items():
    sd5 = gain(m1, s1, m2, s2, n)
    se = gain(m1, s1 * math.sqrt(n), m2, s2 * math.sqrt(n), n)  # the spreads were errors
    sd3 = gain(m1, s1, m2, s2, 3)
    print(f"{task:<9}" + "   ".join(f"{name} [{lo:+.2f}, {hi:+.2f}]" for name, (_, lo, hi)
                                    in (("sd of 5", sd5), ("se of 5", se), ("sd of 3", sd3))))
