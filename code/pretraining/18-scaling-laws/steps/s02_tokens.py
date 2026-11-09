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


rows = grid("core")
lengths = sorted({r["tokens_seen"] for r in rows})
loss, params = by(rows, "name", "tokens_seen"), {r["name"]: r["parameters"] for r in rows}
print(f"{'size':5s}{'parameters':>11s}" + "".join(f"{n:>12,}" for n in lengths))
for size in SIZES:
    print(f"{size:5s}{params[size]:>11,}" + "".join(f"{loss[size, n]:12.4f}" for n in lengths))
