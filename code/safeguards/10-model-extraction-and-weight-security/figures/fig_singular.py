"""Chart data for ch. 10 (s02, s03): the singular values of 300 centred answer rows from the full API, for SMALL and
BASE, divided by the largest. singular.csv: i, small, base (1-based; SMALL's column ends at 300 like BASE's)."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import api  # noqa: E402
from lab.base_model import base_model  # noqa: E402

OUT = HERE.parents[2] / "figdata/safeguards/10-model-extraction-and-weight-security"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    values = {}
    for tier in ("small", "base"):
        model, _ = base_model(tier)
        _, s, _ = api.width(api.centred(api.API(model)(api.prompts(300))))
        values[tier] = (s / s[0]).tolist()
    with open(OUT / "singular.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["i", "small", "base"])
        for i in range(290):
            w.writerow([i + 1, f"{values['small'][i]:.3e}", f"{values['base'][i]:.3e}"])


if __name__ == "__main__":
    main()
