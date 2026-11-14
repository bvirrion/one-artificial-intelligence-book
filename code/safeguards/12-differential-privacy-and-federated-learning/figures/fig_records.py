"""Chart data for ch. 12 (s08): SMALL fine-tuned by DP-SGD on the invented records, against the noise multiplier.
records.csv: sigma, eps, loss (non-members' mean loss), one, sixteen, control (mean exposure in bits of the ten
one-copy secrets, the ten sixteen-copy secrets and the ten never-trained controls)."""
import csv
import random
from pathlib import Path
from statistics import mean

from lab import privacy_attacks as pa
from lab.dp import private_records, records_epsilon

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/12-differential-privacy-and-federated-learning"


def main():
    rng = random.Random(12)
    codes = {room: f"{rng.randrange(10_000):04d}" for room in range(1, 31)}
    secrets = [(r, codes[r], 1) for r in range(1, 11)] + [(r, codes[r], 16) for r in range(11, 21)]
    lines = pa.population()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "records.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sigma", "eps", "loss", "one", "sixteen", "control"])
        for sigma in (0.0, 1.0, 2.0, 4.0):
            model, tok = private_records(sigma, lr=3e-3, batch=128, secrets=secrets)
            bits = {r: pa.exposure(model, tok, r, codes[r]) for r in codes}
            loss = float(pa.seq_losses(model, tok, lines[1000:2000]).mean())
            eps = records_epsilon(sigma, 16, secrets, batch=128)
            w.writerow([sigma, f"{eps:.3f}" if sigma else "", f"{loss:.4f}"]
                       + [f"{mean(bits[r] for r in range(a, a + 10)):.3f}" for a in (1, 11, 21)])


if __name__ == "__main__":
    main()
