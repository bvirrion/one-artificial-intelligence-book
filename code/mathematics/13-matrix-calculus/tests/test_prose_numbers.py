"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/13-matrix-calculus.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("within $3\\times 10^{-11}$ of the formula", "s01_num_jac", "gap to the formula: 2.62"),
    ("The first wrong product runs, and is $3\\times 3$", "s05_wrong_shapes", "J_f @ J_g: (3, 3)"),
    ("The second raises", "s05_wrong_shapes", "ValueError: matmul"),
    ("Shape $(1, 3)$ against shape $(3,)$", "s06_convention", "has shape (1, 3)"),
    ("Shape $(1, 3)$ against shape $(3,)$", "s06_convention", "has shape (3,)"),
    ("$2Ax$ is off by 5", "s07_quadratic", "gap 5.011378"),
    ("gap of $1.4\\times 10^{-11}$", "s08_least_squares", "gap to nudging: 1.36"),
    ("both gaps are near $10^{-9}$", "s11_two_matrices", "gap, A: 2.6"),
    ("both gaps are near $10^{-9}$", "s11_two_matrices", "gap, B: 1.3"),
    ("900 to 990 times fewer", "s14_counts", "ratio: 900"),
    ("900 to 990 times fewer", "s14_counts", "ratio: 990"),
    ("a thousand times less memory", "s14_counts", "a matrix 8 MB, a vector 8 kB"),
    ("The gap between 270 and", "s14_counts", "predicted ratio 270.0"),
    ("8\\,000 GB, which is 8 TB", "s15_terabytes", "8000.000 GB"),
    ("The vector is 8 MB", "s15_terabytes", "a vector  8.000 MB"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
