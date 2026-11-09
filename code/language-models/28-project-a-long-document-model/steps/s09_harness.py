import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import LENGTHS, LONG, SEEDS, long  # noqa: E402
from project import DESIGNS  # noqa: E402

print(f"every design, two seeds, {LONG['steps']} steps of {LONG['batch']} documents of "
      f"{LONG['L']} tokens;\nrecall on 300 documents of each length, laptop seconds for the run")
print("design  seed " + "".join(f"  recall@{L}" for L in LENGTHS) + "  run seconds")
for design in DESIGNS:
    for seed in SEEDS:
        run = long(design, seed)
        print(f"{design:7s} {seed:4d} " + "".join(f"{run['recall'][str(L)]:12.3f}" for L in LENGTHS)
              + f" {run['seconds']:12.0f}")
