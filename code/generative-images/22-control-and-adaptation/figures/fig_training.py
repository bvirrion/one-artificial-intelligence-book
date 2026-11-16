"""Map agreement and caption pass rate over training, read from the captured outputs of s04
and s05. At step 0 the model with everything trained computes exactly what the frozen model
does, as the zero joins do (s03), so its step-0 row is theirs."""
import csv
import re

from _common import HERE, OUT

ROW = re.compile(r"(joins at zero|joins random|everything trained) ?, step +(\d+):"
                 r" map agreement ([\d.]+), caption pass rate ([\d.]+)")
KEY = {"joins at zero": "zero", "joins random": "random", "everything trained": "naive"}
rows = {}
for step in ("s04_control_train", "s05_naive"):
    text = (HERE / "outputs" / f"{step}.txt").read_text()
    for name, n, iou, passed in ROW.findall(text):
        rows.setdefault(int(n), {})[KEY[name]] = (iou, passed)
rows[0]["naive"] = rows[0]["zero"]
with open(OUT / "training.csv", "w", newline="") as f:
    w = csv.writer(f)
    kinds = ("zero", "random", "naive")
    w.writerow(["step"] + [f"{m}_{k}" for k in kinds for m in ("iou", "pass")])
    for n in sorted(rows):
        w.writerow([n] + [v for k in kinds for v in rows[n][k]])
print("written")
