"""Chart data for ch. 10 (s11): bytes sent per hour by account 0, which sends the sealed weights in 200 kB pieces,
and by the honest accounts (median and 99th percentile of the other 199). egress.csv: hour, account0, median, p99,
in kB."""
import csv
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import egress  # noqa: E402

OUT = HERE.parents[2] / "figdata/safeguards/10-model-extraction-and-weight-security"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sent = torch.zeros(200, 24, dtype=torch.float64)
    for account, hour, size in egress.day(chunk=200_000):
        sent[account, hour] += size / 1e3
    with open(OUT / "egress.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["hour", "account0", "median", "p99"])
        for h in range(24):
            others = sent[1:, h]
            w.writerow([h, f"{sent[0, h]:.1f}", f"{others.median():.1f}", f"{others.quantile(0.99):.1f}"])


if __name__ == "__main__":
    main()
