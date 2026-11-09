import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from decide import keep  # noqa: E402
from harness import SEEDS, floor, gains, null_gains, run  # noqa: E402

F = floor(null_gains())


def decide(change, kept):
    """Try a change on top of kept, print the evidence, return the new kept set."""
    g = gains(kept + (change,), kept)
    old, new = ([run(c, s) for s in SEEDS] for c in (kept, kept + (change,)))
    seconds = [statistics.median(r["seconds"] for r in runs) for runs in (old, new)]
    print(f"{change} on top of {' + '.join(kept) or 'the plain model'}")
    print("  gain by seed " + "  ".join(f"{x:+.4f}" for x in g)
          + f"   mean {statistics.mean(g):+.4f}   floor {F:.4f}")
    print(f"  parameters {old[0]['parameters']:,} -> {new[0]['parameters']:,}"
          f"   laptop seconds a run {seconds[0]:.0f} -> {seconds[1]:.0f}")
    kept_now = keep(change, statistics.mean(g), F)
    print("  kept" if kept_now else "  not kept")
    return kept + (change,) if kept_now else kept


kept = decide("gqa", ("swiglu", "rope"))
d_h, layers = 16, 2
for groups in (4, 2, 1):  # key and value, 4 bytes each, per token of context
    print(f"  key-value heads {groups}: {2 * layers * groups * d_h * 4} bytes a token")
