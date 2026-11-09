"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/28-project-fit-a-regression-three-ways.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("An exact match counts as 17, the cap", "s01_fitters", "[1.0, -2.0, 0.5]: 17.00 digits"),
    ("so 0.70 digits means a relative error of 0.2", "s01_fitters", "[1.0, -2.0, 0.6]: 0.70 digits"),
    ("Condition number 1.10. The exact fitters agree to 14 digits, SGD to 3.6", "s03_easy", "condition number 1.10"),
    ("The exact fitters agree to 14 digits, SGD to 3.6", "s03_easy", "digits against np.linalg.lstsq  3.60"),
    ("The exact fitters agree to 14 digits", "s03_easy", "digits against np.linalg.lstsq 13.92"),
    ("16 rows and 7 coefficients for Longley, 82 rows and 11 for Filip", "s04_nist",
     "Filip: 82 rows, 1 predictor(s), 11 certified coefficients"),
    ("The SVD gets 10.93 digits, the normal equations 7.38", "s05_longley", "svd: B1 = 15.0618722715489   digits 10.93"),
    ("The SVD gets 10.93 digits, the normal equations 7.38", "s05_longley", "digits  7.38"),
    ("The normal equations solve with $\\kappa^2 = 2.4 \\cdot 10^{19}$", "s05_longley", "X^T X 2.38e+19"),
    ("Longley's $\\kappa = 4.9 \\cdot 10^9$", "s05_longley", "condition number of X     4.86e+09"),
    ("$B_0$ comes out as $-9.79$ against $-1467$", "s06_filip", "B0  normal -9.787581e+00   NIST -1.467490e+03"),
    ("$B_{10}$ has the wrong sign", "s06_filip", "B10 normal  1.887034e-06   NIST -4.029625e-05"),
    ("The condition number of $X$ is $1.8 \\cdot 10^{15}$", "s06_filip", "condition number of X 1.77e+15"),
    ("Rank 10 of 11, and no digit right", "s07_lstsq", "digits -0.03, reported rank 10 of 11 columns"),
    ("The smallest singular value is $5.7 \\cdot 10^{-16}$ of the largest, below the cut-off of $1.8 \\cdot 10^{-14}$",
     "s07_lstsq", "smallest singular value / largest 5.66e-16"),
    ("below the cut-off of $1.8 \\cdot 10^{-14}$", "s07_lstsq", "= 1.82e-14"),
    ("NumPy~2.2.6 as used here", "s07_lstsq", "NumPy 2.2.6"),
    ("Rank 11 gives 5.66 digits. Gram--Schmidt by hand gives none, NumPy's QR 8.10", "s08_qr",
     "lstsq, rcond 1e-20: rank 11, digits 5.66"),
    ("NumPy's QR 8.10", "s08_qr", "np.linalg.qr: largest entry of Q^T Q - I 6.7e-16, digits 8.10"),
    ("with an entry of $Q^\\top Q - I$ as large as 1", "s08_qr", "Gram-Schmidt: largest entry of Q^T Q - I 1.0e+00"),
    ("keeps $Q^\\top Q$ within $7 \\cdot 10^{-16}$ of $I$", "s08_qr", "6.7e-16"),
    ("bring the condition number to $5.2 \\cdot 10^9$ and the default \\texttt{lstsq} keeps all 11 columns", "s09_scaled",
     "columns of length 1: condition 5.21e+09, lstsq rank 11, digits 8.06"),
    ("In powers of $t$ it falls to $1.2 \\cdot 10^4$, and the SVD fit, translated back, matches 13.77 digits", "s09_scaled",
     "svd: residual SD 3.348010513245429e-03, translated back: digits 13.77"),
    ("In $t$ even the normal equations reach 9.40 digits", "s09_scaled",
     "normal: residual SD 3.348010513245425e-03, translated back: digits 9.40"),
    ("Even at a rate of $10^{-12}$ the coefficients pass $10^{54}$ in one pass", "s10_sgd_raw",
     "rate 1e-12: largest |B| after each pass 1.7e+54"),
    ("Here $L = 1.3 \\cdot 10^{18}$", "s10_sgd_raw", "2 lambda_max(X^T X) / n = 1.3e+18"),
    ("The curvatures still span a factor of $1.3 \\cdot 10^8$", "s11_sgd_filip", "ratio 1.3e+08"),
    ("After 100\\,000 passes the residual is 30 times NIST's, and no digit is right", "s11_sgd_filip",
     "100,000 passes: residual SD 1.0192e-01, digits -0.72"),
    ("Longley, standardised, is easier, at a ratio of 12\\,220", "s12_sgd_longley", "curvature ratio 12220"),
    ("Full batches reach 9.88 digits after 200\\,000 passes", "s12_sgd_longley", "200,000:  9.88"),
    ("Minibatches of 4 stall near one digit", "s12_sgd_longley", "50,000:  1.27"),
    ("The normal equations return $-18\\,374$ and $1\\,838\\,895$ with no error", "s14_duplicate",
     "normal: B1 -1.837389e+04, B7  1.838895e+06, B1 + B7/100 = 15.0618715263"),
    ("An exact copy raises an error instead", "s14_duplicate", "LinAlgError: Singular matrix"),
    ("Rescaling helps every exact method, by 1.6 to 3.6 digits on Longley", "s15_report",
     "normal           13.92            7.38           10.94           -0.02            9.40"),
    ("and on Filip to between 9.4 and 13.8 digits", "s15_report",
     "svd           14.75           10.93           12.56           -0.03           13.77"),
    ("SGD stays below 1.3 throughout", "s15_report",
     "sgd            0.99           -1.09            1.27           -0.00           -0.75"),
    ("so \\texttt{lstsq} scores 17 there by construction", "s15_report", "lstsq           17.00"),
    ("With \\texttt{lstsq}'s default cut-off as the rescue, check (3) fails", "s16_accept",
     "rescue = lstsq, default rcond: fails (3) Filip"),
    ("with the year counted from 1900, check (2) fails", "s16_accept", "year counted from 1900: fails (2) Longley"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
