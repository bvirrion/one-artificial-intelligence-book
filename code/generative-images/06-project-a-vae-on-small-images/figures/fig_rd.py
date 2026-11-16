"""Rate and distortion on the test images for the five betas."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab.genzoo import fashion_vae  # noqa: E402
from s01_acceptance import data  # noqa: E402
from s03_train import rate_distortion  # noqa: E402
from s04_beta_grid import BETAS  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
_, test, _ = data()
with open(OUT / "rate_distortion.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["beta", "rate", "distortion"])
    for beta in BETAS:
        rate, dist = rate_distortion(fashion_vae(beta), test)
        w.writerow([beta, f"{rate:.2f}", f"{dist:.2f}"])
        print(f"beta {beta}: rate {rate:.2f}, distortion {dist:.2f}")
