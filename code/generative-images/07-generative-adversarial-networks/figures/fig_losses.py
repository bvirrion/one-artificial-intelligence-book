"""The DCGAN's losses and the reader's view of its samples every 500 steps (as s10 prints)."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab.genmetrics import fid_from_features  # noqa: E402
from lab.genzoo import fashion_classifier  # noqa: E402
from lab.images import load_fashion  # noqa: E402
from s08_dcgan import trained  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
_, snaps, log = trained()
reader = fashion_classifier()
reference = reader.embed(load_fashion()[2][:500])
with open(OUT / "losses.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "dloss", "gloss", "sure", "frechet"])
    for (step, dl, gl), samples in zip(log, snaps, strict=True):
        sure = float((reader.probs(samples).max(1).values >= 0.9).float().mean())
        w.writerow([step, f"{dl:.3f}", f"{gl:.3f}", f"{sure:.3f}",
                    f"{fid_from_features(reference, reader.embed(samples)):.2f}"])
print("written", OUT / "losses.csv")
