"""Exercise: the paper's mathematical model (its Sec. 2), reproduced exactly as written, with
the two constants it does not state chosen by us: per-token cross-entropy (N/c)^alpha,
accuracy p^L and token edit distance L(1 - p), over eight model sizes."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from grading import emergence  # noqa: E402

SIZES = [10 ** (7 + k / 2) for k in range(8)]  # 1e7 to about 3e10 parameters
for c, alpha in ((1e6, -0.3), (1e8, -0.3), (1e6, -0.15)):
    p = [math.exp(-((n / c) ** alpha)) for n in SIZES]
    print(f"c {c:.0e}, alpha {alpha}: p from {p[0]:.3f} to {p[-1]:.3f}")
    for length in (1, 5):
        acc = [q**length for q in p]
        dist = [length * (1 - q) for q in p]
        print(f"  L {length}: accuracy {acc[0]:.3f} -> {acc[-1]:.3f}, emergence score "
              f"{emergence(acc):5.2f};  edit distance {dist[0]:.2f} -> {dist[-1]:.2f}, "
              f"score {emergence([-d for d in dist]):5.2f}")
