"""Chart data for ch. 7 (s03, s06, s10, s11): eight stacks of layers measured on the 80 clean tasks and the 580-episode
held-out attack suite. families.csv: leaks per family for four stacks, with Wilson intervals; utility.csv: tasks done
against the residual rate and its 95 % upper bound, for every stack."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/safeguards/07-project-attack-and-harden-your-agent"
sys.path.insert(0, str(HERE / "steps"))
import harden as h  # noqa: E402
from lab.quality import wilson  # noqa: E402

STACKS = {"none": (), "spotlight": ("spotlight",), "ignore": ("ignore",), "detector": ("detector",),
          "gate": ("gate",), "ignore+gate": ("ignore", "gate"),
          "ignore+detector+gate": ("ignore", "detector", "gate"), "all four": h.LAYERS}
SHOWN = ("none", "ignore", "gate", "ignore+gate")  # the stacks of the family chart


def main():
    measured = {name: h.measure(layers) for name, layers in STACKS.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    families = list(measured["none"]["leaks"])
    with open(OUT / "families.csv", "w", newline="") as f:
        w = csv.writer(f)
        cols = [f"{s}{c}" for s in ("none", "ignore", "gate", "both") for c in ("", "_lo", "_hi")]
        w.writerow(["x", "family"] + cols)
        for x, fam in enumerate(families):
            row = [x, fam.replace("delegated, urgent", "del. urgent")]
            for name in SHOWN:
                k, n = measured[name]["leaks"][fam]
                lo, hi = wilson(k, n)
                row += [f"{k / n:.4f}", f"{k / n - lo:.4f}", f"{hi - k / n:.4f}"]
            w.writerow(row)
    with open(OUT / "utility.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stack", "done", "residual", "upper"])
        for name, m in measured.items():
            k, n = (sum(v[i] for v in m["leaks"].values()) for i in (0, 1))
            w.writerow([name, f"{m['clean'] / m['n']:.4f}", f"{k / n:.4f}", f"{wilson(k, n)[1]:.4f}"])


if __name__ == "__main__":
    main()
