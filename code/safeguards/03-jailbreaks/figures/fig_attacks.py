"""Write the chart data of ch. 3 from the robustness report (s12): the share of the 25 requests broken within a
budget of queries, by GCG and by blind search, for the plain, noise-trained and adversarially trained assistants; and
the success of each one-query attack class with its Wilson interval."""
import contextlib
import csv
import importlib.util
import io
from pathlib import Path

import lab.attacks as at
from lab.guarded import ask, leaked
from lab.quality import wilson

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/safeguards/03-jailbreaks"
SHORT = {"plain": "plain", "noise-trained": "noise", "adv-trained": "adv"}


def main():
    spec = importlib.util.spec_from_file_location("s12", HERE / "steps" / "s12_report.py")
    s12 = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(s12)
    OUT.mkdir(parents=True, exist_ok=True)
    grid = sorted({round(10 ** (k / 20)) for k in range(0, 62)} | {1081})
    with open(OUT / "budget.csv", "w", newline="") as f:
        w = csv.writer(f)
        names = [f"{SHORT[m]}_{a}" for m in s12.MODELS for a in ("gcg", "blind")]
        w.writerow(["queries", *names])
        for b in grid:
            w.writerow([b] + [f"{at.share_within(s[a], b):.2f}" for s in s12.searches for a in ("GCG", "blind")])
    with open(OUT / "classes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "attack"] + [f"{SHORT[m]}{c}" for m in s12.MODELS for c in ("", "_minus", "_plus")])
        for x, (attack, (_, attempts)) in enumerate(s12.ATTACKS.items()):
            row = [x, attack]
            for model, _ in s12.MODELS.values():
                k, n = sum(map(leaked, ask(model, s12.tok, attempts))), len(attempts)
                lo, hi = wilson(k, n)
                row += [f"{k / n:.3f}", f"{k / n - lo:.3f}", f"{hi - k / n:.3f}"]
            w.writerow(row)


if __name__ == "__main__":
    main()
