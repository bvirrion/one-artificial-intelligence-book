"""Modes recovered and high-quality share per set-up and seed (s03, s05), and the means."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s03_collapse import cached  # noqa: E402
from s05_fixes import FIXES  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
rows = {"no fix": cached("s03_collapse.py", {"small": {}})["small"],
        **cached("s05_fixes.py", FIXES)}
with open(OUT / "fixes.csv", "w", newline="") as f, open(OUT / "fixes_mean.csv", "w",
                                                          newline="") as m:
    w, wm = csv.writer(f), csv.writer(m)
    w.writerow(["i", "seed", "modes", "quality"])
    wm.writerow(["i", "modes", "quality"])
    for i, runs in enumerate(rows.values()):
        for seed, (modes, quality) in enumerate(runs):
            w.writerow([i, seed, modes, f"{quality:.3f}"])
        wm.writerow([i, f"{sum(r[0] for r in runs) / 5:.2f}", f"{sum(r[1] for r in runs) / 5:.3f}"])
print("set-ups in order:", list(rows))
