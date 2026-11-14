"""Three criteria at each stage, with their 95 % Wilson intervals: the eval suite, the shadow
pilot and the three rollout stages, from s03, s04 and s05: stages.csv, an estimate and its
distances to the interval's ends for each criterion."""
import csv
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/agents" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
from criteria import evaluate, judge  # noqa: E402
from rollout import STAGES, stage  # noqa: E402
from traffic import week  # noqa: E402

runs = [("eval", [m[1:] for m in random.Random(2).sample(week(0), 400)]),
        ("pilot", [m[1:] for m in week(1)])]
runs += [(f"{share * 100:.0f}", [m[1:] for m in stage(w, share)[0]]) for w, share in STAGES]
OUT.mkdir(parents=True, exist_ok=True)
NAMES = {"handled": "handled", "status right": "status", "help right": "help"}
with open(OUT / "stages.csv", "w", newline="") as f:
    w = csv.writer(f)
    ends = ("", "plus", "minus")  # the estimate, and its distance to each end
    w.writerow(["x", "stage"] + [f"{c}{e}" for c in NAMES.values() for e in ends])
    for x, (name, messages) in enumerate(runs):
        rows = {r[0]: r[4] for r in judge(evaluate(messages, 2))}
        cells = [[iv.estimate, iv.high - iv.estimate, iv.estimate - iv.low]
                 for iv in (rows[c] for c in NAMES)]
        w.writerow([x, name] + [f"{v:.4f}" for c in cells for v in c])  # no %: a comment
