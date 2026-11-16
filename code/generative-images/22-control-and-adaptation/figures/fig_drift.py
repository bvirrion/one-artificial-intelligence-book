"""Teal when asked, teal when not asked and the right colour, read from the outputs of s08
and s09."""
import csv
import re

from _common import HERE, OUT

ROW = re.compile(r"(before adapting|LoRA, no prior|LoRA, prior [\d.]+) *: teal asked ([\d.]+)"
                 r" \| other colours: teal ([\d.]+), right ([\d.]+)")
NAME = {"before adapting": "before", "LoRA, no prior": "no prior",
        "LoRA, prior 0.5": "prior 0.5", "LoRA, prior 1.0": "prior 1"}
text = "".join((HERE / "outputs" / f"{s}.txt").read_text()
               for s in ("s08_drift", "s09_prior"))
with open(OUT / "drift.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(("setting", "teal", "leak", "kept"))
    for name, teal, leak, kept in ROW.findall(text):
        w.writerow((NAME[name], teal, leak, kept))
print("written")
