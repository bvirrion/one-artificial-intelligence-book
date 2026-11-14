"""Exact data for chapter 15's chart: for each question, the actions that answered it, by where
each stands on the day of reading (against the party, open, measures taken, for the party)."""
import contextlib
import csv
import io
import runpy
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "industry" / HERE.name
QUESTIONS = ["lawful_basis", "transparency", "accuracy", "minors", "security", "assessment",
             "liability"]
SIDES = ["against", "open", "measures", "for"]


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        s = runpy.run_path(str(HERE / "steps" / "s04_status.py"), run_name="lib")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "questions.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["y", "question", *SIDES])
        for y, q in enumerate(reversed(QUESTIONS)):
            tally = Counter(s["CLASS"][s["status"](r)["outcome"]] for r in s["actions"]
                            if q in r["questions"].split(";"))
            w.writerow([y, q.replace("_", " "), *(tally[k] for k in SIDES)])


if __name__ == "__main__":
    main()
