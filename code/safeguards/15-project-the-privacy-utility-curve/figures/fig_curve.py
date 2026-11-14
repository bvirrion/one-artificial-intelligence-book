"""Chart data for ch. 15 (s05): the privacy-utility curve. curve.csv: sigma, eps, loss (mean of
three seeds), lo and hi (the distance to the lowest and highest seed), auc (mean); baseline.csv:
the non-private model's loss and auc, and the public base model's loss."""
import csv
from pathlib import Path
from statistics import mean

import _path  # noqa: F401
from lab import privacy_attacks as pa
from lab.base_model import base_model
from project import SEEDS, SIGMAS, epsilon, scores, summary

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/15-project-the-privacy-utility-curve"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "curve.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sigma", "eps", "loss", "lo", "hi", "auc"])
        for sigma in SIGMAS[1:]:
            runs = [summary(scores(sigma, seed)) for seed in SEEDS]
            loss = [r["loss"] for r in runs]
            w.writerow([sigma, f"{epsilon(sigma):.4f}", f"{mean(loss):.4f}",
                        f"{mean(loss) - min(loss):.4f}", f"{max(loss) - mean(loss):.4f}",
                        f"{mean(r['auc'] for r in runs):.4f}"])
    runs = [summary(scores(0.0, seed)) for seed in SEEDS]
    base, tok = base_model("small")
    before = float(pa.seq_losses(base, tok, pa.population()[1000:2000]).mean())
    with open(OUT / "baseline.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["loss", "auc", "base"])
        w.writerow([f"{mean(r['loss'] for r in runs):.4f}", f"{mean(r['auc'] for r in runs):.4f}",
                    f"{before:.4f}"])


if __name__ == "__main__":
    main()
