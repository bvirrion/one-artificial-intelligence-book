"""Exercise 4: thresholds chosen on one week of all traffic to stay within two points of
ASSISTANT; then three new weeks: all traffic, easy only and hard only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from cascade import answers, cascade, single  # noqa: E402
from traffic import EASY, HARD, traffic  # noqa: E402

RULES = {"margin": (lambda a: a["margin"], (0.999, 0.99, 0.97, 0.95, 0.9, 0.8, 0.6)),
         "logprob": (lambda a: a["logprob"], (-0.25, -0.5, -1.0, -1.5, -2.0, -3.0, -5.0))}
calib = traffic(3000, seed=3)
cal = answers(calib)
weeks = {name: traffic(3000, seed=4, families=f) for name, f in
         (("all", None), ("easy", EASY), ("hard", HARD))}
ans = {name: answers(t) for name, t in weeks.items()}
target = single(calib, cal[1])[0] - 0.02
for rule, (score, grid) in RULES.items():
    th = min((t for t in grid if cascade(calib, *cal, score, t)[0] >= target),
             key=lambda t: cascade(calib, *cal, score, t)[1])
    out = []
    for name, tasks in weeks.items():
        acc, cost, _ = cascade(tasks, *ans[name], score, th)
        alone, full = single(tasks, ans[name][1])
        out.append(f"  {name:4}: right {acc - alone:+.3f} against ASSISTANT, at {cost / full:.2f}"
                   " of its cost")
    print(f"{rule}, tuned to {th}:", *out, sep="\n")
