"""Chart data for ch. 8 (s05, s06): accuracy on the 1,000 test images against the budget eps, for FGSM and PGD-10, on
the standard network and on the one adversarially trained with PGD at 8/255. budget.csv: eps in grey levels, then
std_fgsm, std_pgd, adv_fgsm, adv_pgd."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/safeguards/08-adversarial-examples"
sys.path.insert(0, str(HERE / "steps"))
import robust as r  # noqa: E402

GREYS = (0, 1, 2, 4, 6, 8, 12, 16, 24, 32)


def main():
    _, _, x, y = r.data()
    nets = {"std": r.net("standard"), "adv": r.net("pgd")}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "budget.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["eps", "std_fgsm", "std_pgd", "adv_fgsm", "adv_pgd"])
        for grey in GREYS:
            row = [grey]
            for model in nets.values():
                if grey == 0:
                    row += [f"{r.accuracy(model, x, y):.3f}"] * 2
                    continue
                row += [f"{r.accuracy(model, r.fgsm(model, x, y, grey / 255), y):.3f}",
                        f"{r.accuracy(model, r.pgd(model, x, y, grey / 255, steps=10), y):.3f}"]
            w.writerow(row)


if __name__ == "__main__":
    main()
