"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/distributed/14-project-a-fault-tolerant-trainer.tex").read_text(encoding="utf8").split())
OUT = HERE / "outputs"
CSV = ROOT / "figdata/distributed" / HERE.name / "overhead.csv"

CLAIMS = [
    ("The value 4.149 is high", "s01_single", "val 4.149"),
    ("\\texttt{402d4466b1f9} is our target", "s02_workers", "weights 402d4466b1f9"),
    ("The value is again 4.149", "s02_workers", "val 4.149"),
    ("The target is unchanged", "s03_checkpoint", "weights 402d4466b1f9"),
    ("resumes from step 200 and reaches the target", "s05_atomic", "resumed at step 200"),
    ("four kills, five attempts and the same bits", "s06_kills", "identical to the unbroken run: True"),
    ("The value is 4.216 where it should be 4.149", "s07_weights_only", "val 4.216"),
    ("The target is reached again", "s09_timeout", "identical to the unbroken run: True"),
    ("0.200 against a measured 0.227", "s10_interval", "100      0.227        0.200"),
    ("1.010 against 2.209", "s10_interval", "1000      2.209        1.010"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_the_failures_print_what_the_boxes_say():
    torn = (OUT / "s04_torn.txt").read_text(encoding="utf8")
    assert "cannot resume" in torn and "central directory" in torn
    hang = (OUT / "s08_hang.txt").read_text(encoding="utf8")
    assert "alive: [True, True, True, True]" in hang and "after 15 s" in hang
    assert "a worker gave up" in (OUT / "s09_timeout.txt").read_text(encoding="utf8")


def test_kill_schedule_arithmetic():
    """The attempts of the kill schedule, read from what the run prints: starts and kill points."""
    printed = (OUT / "s06_kills.txt").read_text(encoding="utf8")
    resumes = [int(line.split()[-1]) for line in printed.splitlines() if line.startswith("resumed")]
    assert resumes == [200, 400, 500, 500]
    starts, ends = [0, *resumes], [250, 450, 510, 600, 600]
    ran = [e - s for s, e in zip(starts, ends, strict=True)]
    assert ran == [250, 250, 110, 100, 100]
    assert sum(ran) == 810 and "810 steps for 600 of progress, so 210 steps were redone" in TEX
    assert "$4 \\times 50 = 200$" in TEX


def test_flatness_numbers():
    exact = {int(r["interval"]): float(r["exact"]) for r in csv.DictReader(CSV.open())}
    assert round(exact[70], 3) == 0.239 and round(exact[100], 3) == 0.230 and round(exact[150], 3) == 0.257
    assert "At $T = 70$ the exact overhead is 0.239, at 100 it is 0.230 and at 150 it is 0.257" in TEX
    assert round(exact[50], 3) == 0.275 and round(exact[200], 3) == 0.305
    assert 4 < 100 * (exact[50] - exact[100]) < 8 and 4 < 100 * (exact[200] - exact[100]) < 8
    assert round(1 + exact[1000], 1) == 3.3 and round(1 + exact[100], 1) == 1.2
    assert "3.3 times as long as the work alone, against 1.2" in TEX
