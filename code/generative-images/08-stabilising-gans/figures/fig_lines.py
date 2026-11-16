"""The parallel lines of s01 at more offsets: exact W1 and JS, and the trained discriminator's JS."""
import csv
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_lines import game  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "lines.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["theta", "w1", "js", "js_trained"])
    for theta in (1.0, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01):
        w.writerow([theta, theta, f"{math.log(2):.4f}", f"{game(theta)[0]:.4f}"])
print("written", OUT / "lines.csv")
