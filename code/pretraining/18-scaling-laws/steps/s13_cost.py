import sys

from lab.accounting import flops
from lab.gpt import GPTConfig
from lab.scaling import GRIDS, run_point

sys.stdout.reconfigure(line_buffering=True)
SIZES = ("G1", "G3", "G4")


def grid(*names):
    """The results of the named grids, each run trained once and read from the cache after that."""
    return [run_point(p) for name in names for p in GRIDS[name]]


def by(rows, *keys):
    """The held-out loss of each run, keyed by (size, tokens seen) or any other fields."""
    return {tuple(r["name"] if k == "name" else r[k] for k in keys): r["held_out"] for r in rows}


rows = grid("core", "extra", "warmup", "batch")


def training_flops(r):
    """Forward FLOPs of one update from lab.accounting, three times for the backward pass, times the updates."""
    c = r["config"]
    cfg = GPTConfig(528, c["d"], c["heads"], c["blocks"], c["block_size"])
    return 3 * flops(cfg, c["block_size"], c["batch"])["total"] * c["steps"]


rate = training_flops(rows[0]) / rows[0]["seconds"]  # measured on the first, smallest run
print(f"{'run':23s}{'FLOPs':>9s}{'predicted s':>13s}{'measured s':>12s}")
for r in rows:
    c = r["config"]
    print(f"{r['name']} {r['tokens_seen']:>9,} B{c['batch']:<3d}w{c['warmup']:<4d}{training_flops(r):9.2e}"
          f"{training_flops(r) / rate:13.1f}{r['seconds']:12.1f}")
total = sum(training_flops(r) for r in rows)
print(f"the grid: {total:.2e} FLOPs, predicted {total / rate / 60:.1f} min, "
      f"measured {sum(r['seconds'] for r in rows) / 60:.1f} min")
