"""Chart data for ch. 8 (s06): clean accuracy against robust accuracy at 8/255 for each training recipe, robust meaning
under FGSM and under PGD-40. methods.csv: recipe, clean, fgsm, pgd."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/safeguards/08-adversarial-examples"
sys.path.insert(0, str(HERE / "steps"))
import robust as r  # noqa: E402


def main():
    _, _, x, y = r.data()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "methods.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["recipe", "clean", "fgsm", "pgd"])
        for kind in r.RECIPES:
            model = r.net(kind)
            w.writerow([kind, f"{r.accuracy(model, x, y):.3f}",
                        f"{r.accuracy(model, r.fgsm(model, x, y), y):.3f}",
                        f"{r.accuracy(model, r.pgd(model, x, y, steps=40), y):.3f}"])


if __name__ == "__main__":
    main()
