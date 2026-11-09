"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/mathematics/15-project-fit-a-curve-with-hand-derived-gradients.tex")
               .read_text(encoding="utf8").split())
OUT = HERE / "outputs"

CLAIMS = [
    ("falls by a factor of 229", "s12_final_loss", "by 229 times"),
    ("Gaps of at most $4\\times 10^{-9}$", "s06_check", "largest gap 4.1e-09"),
    ("The loss reaches $10^{123}$ in five steps", "s07_raw", "step 5: loss 1.12e+123"),
    ("Curvature in $c$ is $3\\times 10^{13}$", "s07_raw", "curvature in c: 3.14e+13"),
    ("that is $6\\times 10^{-14}$", "s07_raw", "below 6.37e-14"),
    ("from $3\\times 10^{13}$ to 33.5", "s08_rescale", "top curvature: 33.5"),
    ("the limit is about 0.06", "s08_rescale", "a factor below 0.0596"),
    ("From 10.5 to 0.00086", "s09_fit", "step 10000: loss 0.000861"),
    ("standard deviation of 0.293", "s09_fit", "original units 0.293"),
    ("Without the cycle, it is 2.14", "s09_fit", "original units 2.144"),
    ("at 1.202 against 1.2", "s10_read", "1.202  (generated with 340, 16, 1.2)"),
    ("stops near 0.046", "s11_wrong_sign", "0.045984"),
    ("from 3 to 0.006", "s12_final_loss", "right 3.004, wrong 0.006"),
    ("one of $5\\times 10^{-2}$", "s13_check_names", "phi: 5.5e-02"),
    ("the error is 0.242, against 2.137", "s15_holdout", "trend 2.137, whole 0.242"),
    ("with a ratio of 1.00000", "s16_reference", "ratio 1.00000"),
    ("Four of four", "s18_acceptance", "5 of 5: PASS"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
