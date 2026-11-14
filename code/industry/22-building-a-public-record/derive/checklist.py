"""Check each project folder of the committed books against five reproducibility items, adapted
from the NeurIPS paper checklist's questions 5 to 8 (code and instructions, data, training details,
error bars, compute), by what its files state: a pattern found in its steps or captured outputs.
Presence only: whether a stated detail is true is not checked. Reads a clean copy of the last
commit; writes data/industry/record_checklist.csv. Run by hand; quick."""
import csv
import re
import subprocess
import tempfile
from pathlib import Path

from audit_record import step_files  # the same steps as the audit: sNN_* in any of four languages

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data/industry"
BOOKS = ["mathematics", "classical-ml", "deep-learning", "reinforcement-learning", "language-models",
         "pretraining", "distributed", "post-training", "inference"]
ITEMS = {  # item: (where, pattern)
    "code and run order": ("steps", r"."),
    "data in the copy": ("steps", None),
    "training details": ("steps", r"\b(lr|learning_rate|batch(_size)?|epochs?|n_steps|steps)\s*=\s*[\d.]"),
    "error bars or seeds": ("outputs", r"±|\+/-|\bstd\b|standard error|interval|seeds?\b"),
    "compute stated": ("outputs", r"\d\s*(s|ms|seconds?|minutes?)\b|\bcpu\b|threads?\b|wall"),
}
OUTSIDE = r"\.data-cache|urlretrieve|requests\.get|load_dataset\(|https?://"


def text(folder, sub, pattern):
    d = folder / sub
    return "\n".join(p.read_text(encoding="utf8", errors="replace") for p in sorted(d.glob(pattern))) \
        if d.is_dir() else ""


def main():
    with tempfile.TemporaryDirectory(prefix="record-check-") as tmp:
        copy = Path(tmp)
        tar = subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar", "HEAD", "code"],
                             capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(copy)], input=tar, check=True)
        rows = []
        for slug in BOOKS:
            for folder in sorted((copy / "code" / slug).glob("*-project-*")):
                steps = "\n".join(p.read_text(encoding="utf8", errors="replace") for p in step_files(folder))
                outs = text(folder, "outputs", "*.txt")
                has = {"code and run order": bool(steps) and (folder / "steps/SEQUENCE.txt").exists(),
                       "data in the copy": bool(steps) and not re.search(OUTSIDE, steps)}
                for item, (where, rx) in ITEMS.items():
                    if rx and item not in has:
                        has[item] = bool(re.search(rx, steps if where == "steps" else outs, re.I))
                rows += [[slug, folder.name, item, int(has[item]), "own"] for item in ITEMS]
    with (OUT / "record_checklist.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["slug", "chapter", "item", "stated", "ledger"])
        w.writerows(rows)
    print(f"{len(rows) // len(ITEMS)} projects checked against {len(ITEMS)} items")


if __name__ == "__main__":
    main()
