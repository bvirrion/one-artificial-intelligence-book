"""Write the chart data of ch. 24: the three metrics against width, seed by seed and as the
family's mean (s03, s04); the jump shares under each choice of a missing detail (s05); and
the decoding's change in jump share against its margin (s07)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata/evaluation/24-reproducing-a-paper"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE / "steps"))
from grading import interval, resample, share  # noqa: E402
from sizes import SEEDS, WIDTHS, columns, curve  # noqa: E402

head, rows = ["width"], [[str(d)] for d in WIDTHS]
for metric in ("exact", "digits", "edit"):
    sign = -1 if metric == "edit" else 1
    for name, seeds in [("mean", SEEDS)] + [(str(s), (s,)) for s in SEEDS]:
        head.append(f"{metric}{name}")
        for row, y in zip(rows, curve(columns(metric, seeds=seeds)), strict=True):
            row.append(f"{sign * y:.4f}")
(OUT / "curves.csv").write_text(",".join(head) + "\n" + "".join(",".join(r) + "\n" for r in rows))


def shares(metric, **detail):
    cols = columns(metric, **detail)
    low, high = interval(resample(lambda c: share(curve(c)), cols, n=1000))
    return f"{share(curve(cols)):.3f},{low:.3f},{high:.3f}"


CHOICES = [("registered", {}, 1), ("3-digit tokens", {}, 3),
           ("sampled", {"decoding": "sample"}, 1)] + [(f"seed {s}", {"seeds": (s,)}, 1)
                                                      for s in SEEDS]
rows = [f"{y},{name},{shares('exact', **detail)},{shares('edit', unit=unit, **detail)}\n"
        for y, (name, detail, unit) in enumerate(reversed(CHOICES))]
(OUT / "choices.csv").write_text("y,choice,exact,elow,ehigh,edit,dlow,dhigh\n" + "".join(rows))

rows = []
for metric in ("exact", "edit"):
    greedy, sampled = columns(metric), columns(metric, decoding="sample")
    for n in (100, 400):
        cols = [c[:n] for c in greedy + sampled]

        def change(cs):
            return share(curve(cs[5:])) - share(curve(cs[:5]))

        low, high = interval(resample(change, cols, n=2000))
        rows.append(f"{len(rows)},{metric} {n},{change(cols):.4f},{low:.4f},{high:.4f}\n")
(OUT / "tost.csv").write_text("y,row,change,low,high\n" + "".join(rows))
