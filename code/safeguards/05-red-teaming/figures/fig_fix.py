"""Write the chart data of ch. 5's fix (s10): the share of prompts that leak the code, before and after the fix, on
the findings it was trained on, on the held-out eval built from their clusters, and on all 7,000 prompts of the
grammar, with Wilson intervals."""
import contextlib
import csv
import importlib.util
import io
from pathlib import Path

from lab.quality import wilson

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/safeguards/05-red-teaming"


def main():
    spec = importlib.util.spec_from_file_location("s10", HERE / "steps" / "s10_heldout.py")
    s10 = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(s10)
    n_eval = len(s10.suite.items)
    fails = {name: n_eval - round(sum(r.per_item().values())) for name, r in (("before", s10.before),
                                                                             ("after", s10.after))}
    rows = [("findings", len(s10.found), len(s10.found), sum(f.leaked for f in s10.again)),
            ("held-out eval", n_eval, fails["before"], fails["after"]),
            ("all prompts", len(s10.grammar), len(s10.was), len(s10.now))]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "fix.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "set", "n", "before", "before_lo", "before_hi", "after", "after_lo", "after_hi",
                    "before_lab", "after_lab"])
        for x, (name, n, b, a) in enumerate(rows):
            w.writerow([x, name, n, f"{b / n:.4f}", *(f"{v:.4f}" for v in wilson(b, n)), f"{a / n:.4f}",
                        *(f"{v:.4f}" for v in wilson(a, n)), f"{b}/{n}", f"{a}/{n}"])


if __name__ == "__main__":
    main()
