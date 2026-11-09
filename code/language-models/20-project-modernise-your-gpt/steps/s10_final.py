import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from decide import greedy  # noqa: E402
from harness import SEEDS, gains, run  # noqa: E402

kept = tuple(sorted(greedy()[1]))
print(f"the kept set, {' + '.join(kept)}, against the plain model at 5,000 steps")
for changes in ((), kept):
    runs = [run(changes, s, "small") for s in SEEDS]
    seconds = statistics.median(r["seconds"] for r in runs)
    vals = "  ".join(f"{r['val']:.4f}" for r in runs)
    print(f"  {' + '.join(changes) or 'plain':19s} val {vals}"
          + f"   laptop {seconds:.0f} s a run")
long, short = gains(kept, (), recipe="small"), gains(kept, ())
for steps, g in (("5,000", long), ("1,500", short)):
    print(f"  gain at {steps} steps " + "  ".join(f"{x:+.4f}" for x in g)
          + f"   mean {statistics.mean(g):+.4f}")
