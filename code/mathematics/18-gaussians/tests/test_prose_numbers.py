"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/18-gaussians.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("the nearest of the points is 29 away", "s15_shell", "nearest 29.07"),
    ("the farthest is 34", "s15_shell", "farthest 34.01"),
    ("a variance of 15.95, four times too much", "s02_std_not_var", "sample variance 15.951"),
    ("Variance 6.246 against 6.25", "s03_sums", "variance 6.2460"),
    ("within 0.0023 of the identity", "s05_rotation", "0.0023"),
    ("an off-diagonal entry near 0.8", "s06_correlated", "0.8006"),
    ("The eigenvalues are 0.2 and 2.8", "s07_ellipse", "eigenvalues: [0.2 2.8]"),
    ("with 5.44 where we asked for 2", "s09_wrong_factor", "[[5.437 3.599]"),
    ("An eigenvalue of $-0.8$", "s10_not_pd", "eigenvalues: [-0.8  1.9  1.9]"),
    ("Both densities are exactly 0.0", "s11_log_density", "density at x: 0.0  at y: 0.0"),
    ("more likely by $e^{103}$", "s11_log_density", "e^103.0"),
    ("the log-determinant is about $-978$", "s12_solve", "-978.35"),
    ("\\texttt{det} underflows to 0", "s12_solve", "np.linalg.det(S): 0.0"),
    ("about 50 times smaller", "s12_solve", "residual with inv:   1.84e-11"),
    ("about 50 times smaller", "s12_solve", "residual with solve: 3.37e-13"),
    ("The variance stays near 0.56", "s14_conditional", "0.5600"),
    ("The norms run from 29.07 to 34.01", "s15_shell", "nearest 29.07  mean 31.63  farthest 34.01"),
    ("$\\sqrt d = 31.62$", "s15_shell", "sqrt(d): 31.62"),
    ("by $e^{423}$", "s15_shell", "log density at the origin: -918.9"),
    ("by $e^{423}$", "s15_shell", "log density at the nearest point: -1341.6"),
    ("half the time $x + y$ is exactly 0", "s16_uncorrelated", "P(x + y = 0): 0.4998"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
