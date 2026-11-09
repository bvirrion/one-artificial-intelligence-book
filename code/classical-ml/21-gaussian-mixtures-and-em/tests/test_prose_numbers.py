"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/classical-ml/{HERE.name}.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("$-1\\,230.42$ at the true parameters and $-1\\,557.22$ at a guess", "s01_mixture",
     "log-likelihood at the true parameters: -1230.42"),
    ("with probability 0.972, at $x = 4$ with 0.0, and at $x = 0.3$ with 0.449", "s02_e_step", "[0.972, 0.449, 0.0]"),
    ("from $-1\\,557.22$ to $-1\\,237.38$", "s03_m_step", "log-likelihood -1237.38"),
    ("185 iterations, and the assertion never fired", "s04_loop", "EM: 185 iterations"),
    ("weights 0.404 and 0.596, means $-0.917$ and 2.04 and deviations 1.033 and 1.417", "s04_loop",
     "fitted: {'w': [0.404, 0.596], 'mu': [-0.917, 2.04], 'sd': [1.033, 1.417]}"),
    ("The final log-likelihood, $-1\\,229.44$", "s04_loop", "... -1229.44"),
    ("28 iterations. The weights 0.226, 0.449 and 0.324", "s05_gmm", "weights [0.226, 0.449, 0.324]"),
    ("3.2 percent of the points have no responsibility above 0.9", "s05_gmm", "above 0.9: 0.032"),
    ("$-2\\,329.4456$, to every printed digit", "s11_elbo", "= -2329.4456; log-likelihood -2329.4456"),
    ("or $2.3 \\times 10^{-13}$ once", "s12_sequence", "2.3e-13"),
    ("23 passes against 43", "s15_incremental", "within 0.1 of the maximum after 23 passes"),
    ("weight 0.248, deviations 0.956 and 0.088", "s15_incremental", "weight 0.248, means [-0.064, -0.2], deviations [0.956, 0.088]"),
    ("its covariance becomes exactly zero", "s06_collapse", "covariance [[0.0, -0.0], [-0.0, 0.0]]"),
    ("$-1\\,848.46$, $-1\\,839.31$, $-1\\,832.40$", "s07_floor", "log-likelihood -1832.40"),
    ("reaches $-1\\,766.29$", "s07_floor", "log-likelihood -1766.29"),
    ("350 of the 400 rows of responsibilities are NaN", "s08_underflow", "350 of 400 rows of responsibilities are nan"),
    ("split the rows 200 and 200", "s08_underflow", "rows given to the first component 200"),
    ("49 of 50 starts reach $-1\\,732.23$; one stops at $-1\\,833.61$", "s09_restarts",
     "best log-likelihood -1732.23, worst -1833.61"),
    ("from 0.518 to 0.999", "s10_hard_limit", "0.01                  0.999"),
    ("to an ARI of 0.95 and 0.93", "s10_hard_limit", "0.1                  0.987                          0.950"),
    ("The BIC is smallest at 4 components, 3\\,766.3", "s13_bic", "4          -1809.6   3766.3"),
    ("$-1\\,732.2269$; means within $2 \\times 10^{-5}$, weights within $3 \\times 10^{-6}$", "s14_library",
     "in the means 1.9e-05, in the weights 2.1e-06"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_one_restart_of_fifty_is_worse():
    assert "share within 0.01 of the best: 0.98" in (OUT / "s09_restarts.txt").read_text(encoding="utf8")
