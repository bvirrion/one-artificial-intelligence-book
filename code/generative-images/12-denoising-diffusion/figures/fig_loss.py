"""The loss by step, in bands of 20 steps, for the model told the step and the one not told
(s06, s08), on 4,000 fresh points per band."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s06_train import loss_by_step, trained  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
bands = [(lo, lo + 19) for lo in range(1, 1001, 20)]
told, blind = (loss_by_step(trained(use_t=u), bands) for u in (True, False))
with open(OUT / "loss.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "told", "blind"])
    for (lo, hi), a, b in zip(bands, told, blind, strict=True):
        w.writerow([(lo + hi) / 2, f"{a:.4f}", f"{b:.4f}"])
print("bands:", len(bands))
