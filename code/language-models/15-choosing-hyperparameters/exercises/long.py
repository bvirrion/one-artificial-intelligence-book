"""Exercise 5: do the depth-width rankings of 1,500 steps hold at 6,000? One seed per shape, cached; about 8 minutes
cold. The recipe is the grid's with four times the steps and four times the warm-up."""
import json
import sys
from pathlib import Path

from lab.runcache import cached_run, fingerprint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grid  # noqa: E402

HERE = Path(__file__).resolve().parent
SHAPES = ((96, 1), (64, 2), (48, 4))


def run_long(d, layers, seed=1):
    config = grid.point(d=d, layers=layers)
    key = fingerprint(HERE / "long.py", HERE / "long_run.py", HERE / "grid.py", *grid.LAB)
    stem = f"lm15-long-d{d}-layers{layers}-seed{seed}-{key}"
    command = [sys.executable, str(HERE / "long_run.py"), json.dumps(config), str(seed), stem]
    cache = cached_run(stem, command, outputs=(".json",))
    return json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))


if __name__ == "__main__":
    print("  d   N   val at 1,500 steps (seed 1)   val at 6,000 steps (seed 1)")
    for d, layers in SHAPES:
        short = grid.run(1, d=d, layers=layers)["val"]
        print(f"{d:3d} {layers:3d} {short:26.3f} {run_long(d, layers)['val']:29.3f}")
