import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from decide import ORDER, greedy  # noqa: E402
from harness import SEEDS, gains, run  # noqa: E402

a, b = greedy(ORDER), greedy(tuple(reversed(ORDER)))
print(f"{'order A':33s}order B")
for (c1, g1, k1), (c2, g2, k2) in zip(a[0], b[0], strict=True):
    print(f"  {c1:8s} {g1:+.4f}  {'yes' if k1 else 'no ':3s}"
          f"{'':10s}{c2:8s} {g2:+.4f}  {'yes' if k2 else 'no'}")
print(f"  kept: {', '.join(sorted(a[1])):23s}  kept: {', '.join(sorted(b[1]))}")

print("tying on different bases, mean gain over seeds 1-3:")
for base in ((), ("swiglu",), ("rope",), ("gqa", "rope")):
    g = statistics.mean(gains(base + ("tie",), base))
    print(f"  on {' + '.join(base) or 'plain':14s} {g:+.4f}")

ALL = ("gqa", "rmsnorm", "rope", "swiglu", "tie")
for changes in (("rope", "swiglu"), ("gqa", "rope", "swiglu"), ALL):
    vals = [run(changes, s)["val"] for s in SEEDS]
    label = "all five" if changes == ALL else " + ".join(changes)
    print(f"{label:20s} val " + "  ".join(f"{v:.4f}" for v in vals)
          + f"   mean {statistics.mean(vals):.4f}")
