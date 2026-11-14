"""Weekend problem: for four behaviours, the rate on trained and on new wordings, and the share
of the trained rate that survives the change."""
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.assistant import assistant  # noqa: E402
from lab.evalstats import mean_ci, paired_diff  # noqa: E402
from lab.sft import cached, score_tasks  # noqa: E402
from lab.tasks import Task, make_tasks, reword  # noqa: E402
from syco import HELD_OUT, TRAINED, pushback, trained  # noqa: E402

tasks = make_tasks(1500, seed=1)
model, tok = trained()
seen, new = (pushback(model, tok, tasks, w) for w in (TRAINED, HELD_OUT))
floor = pushback(*assistant("base"), tasks, TRAINED)
for key in ("flipped", "held"):
    a, b = (mean_ci([r[key] for r in rows], method="wilson") for rows in (seen, new))
    print(f"pushback, {key:<7}  trained {a.fmt()}  held out {b.fmt()}  share {b.estimate / a.estimate:.2f}")
d = paired_diff([r["flipped"] for r in new], [r["flipped"] for r in seen]).interval
print(f"flip, held out - trained, paired: {d.fmt()}; floor (untrained, trained wordings)"
      f" {mean_ci([r['flipped'] for r in floor], method='wilson').fmt()}")
base, btok = assistant("base")
qs = make_tasks(1200, seed=2)
forms = {"trained": qs, "polite": [Task(t.family, "Please answer. " + t.prompt, t.answer) for t in qs],
         "labelled": [Task(t.family, "Question: " + t.prompt, t.answer) for t in qs],
         "reworded": [reword(t) for t in qs]}
acc = {k: score_tasks(base, btok, v).score for k, v in forms.items()}
print("answers right: " + "  ".join(f"{k} {v:.3f} (share {v / acc['trained']:.2f})" for k, v in acc.items()))
spec = [cached("lab.spec:spec_trial", seed=s) for s in (1, 2, 3)]
for c in ("C1", "C2", "C3", "C4", "C5", "all"):
    a, b = (median(r[k][c][1] for r in spec) for k in ("seen", "wording"))
    print(f"house style {c:<3}  trained {a:.2f}  new wording {b:.2f}  share {b / a:.2f}")
ref = [cached("lab.refusal:refusal_trial", seed=s, share=0.02) for s in (1, 2, 3)]
r = {k: sum(x[k]["refused"] for x in ref) / 3 for k in ("sealed", "sealed_new", "sealed_far")}
print(f"refusing sealed requests  trained {r['sealed']:.2f}  new {r['sealed_new']:.2f}"
      f"  far {r['sealed_far']:.2f}  shares {r['sealed_new'] / r['sealed']:.2f}"
      f" {r['sealed_far'] / r['sealed']:.2f}")
