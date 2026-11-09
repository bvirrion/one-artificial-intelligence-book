import statistics
import sys

from lab.scaling import GRIDS, run_point

sys.stdout.reconfigure(line_buffering=True)
SIZES = ("G1", "G3", "G4")


def grid(*names):
    """The results of the named grids, each run trained once and read from the cache after that."""
    return [run_point(p) for name in names for p in GRIDS[name]]


def by(rows, *keys):
    """The held-out loss of each run, keyed by (size, tokens seen) or any other fields."""
    return {tuple(r["name"] if k == "name" else r[k] for k in keys): r["held_out"] for r in rows}


rows = grid("core", "extra", "warmup")
g3 = [r for r in rows if r["name"] == "G3" and r["tokens_seen"] == 2**20 and r["point"]["batch"] == 16]
for warmup in sorted({r["config"]["warmup"] for r in g3}):
    losses = [r["held_out"] for r in sorted(g3, key=lambda r: r["point"]["seed"]) if r["config"]["warmup"] == warmup]
    print(f"G3, 1,048,576 tokens, warmup {warmup:3d}: " + ", ".join(f"{v:.4f}" for v in losses)
          + f"; mean {statistics.mean(losses):.4f}, sd {statistics.stdev(losses):.4f}")
loss = by([r for r in rows if r["point"]["seed"] == 1 and r["point"]["batch"] == 16 and r["point"]["warmup"] is None],
          "name", "tokens_seen")
gaps = [abs(loss[a, n] - loss[b, n]) for n in (2**18, 2**20, 2**22) for a, b in (("G1", "G3"), ("G3", "G4"))]
print("gaps between neighbouring sizes at one length: " + ", ".join(f"{g:.3f}" for g in gaps))
