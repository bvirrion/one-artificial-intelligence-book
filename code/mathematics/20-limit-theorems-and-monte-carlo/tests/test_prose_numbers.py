"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/20-limit-theorems-and-monte-carlo.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("Off by 0.2 after 10 flips, and by 0.00019 after a million", "s01_running", "flips: 0.30000   off by 0.20000"),
    ("Off by 0.2 after 10 flips, and by 0.00019 after a million", "s01_running", "off by 0.00019"),
    ("The slope is $-0.499$", "s02_root_n", "slope on log scales: -0.499"),
    ("the bound says 0.25, and the truth is 0.035", "s03_chebyshev", "= 0.035115   Chebyshev's bound 0.2500"),
    ("0.0625 against 0.000046", "s03_chebyshev", "= 0.000046   Chebyshev's bound 0.0625"),
    ("jumps to $-1.85$ and comes back to $-0.43$", "s04_cauchy", "-1.8533"),
    ("jumps to $-1.85$ and comes back to $-0.43$", "s04_cauchy", "-0.4278"),
    ("Its median is 0.0008", "s04_cauchy", "median of the Cauchy sample: 0.0008"),
    ("0.0314 above 2 at $n = 30$, where the Gaussian puts 0.0228", "s05_clt", "exponential  30   0.6841     0.9563     0.0314"),
    ("0.0314 above 2 at $n = 30$, where the Gaussian puts 0.0228", "s05_clt", "0.6827     0.9545     0.0228"),
    ("At $n = 5$, 0.81", "s06_skew", "     5   0.8078"),
    ("the usual ``large enough'', 0.92", "s06_skew", "    30   0.9179"),
    ("Only at 1\\,000 does it reach 0.95", "s06_skew", "  1000   0.9497"),
    ("gives 1.0 against 2.55", "s08_ball", "2.55016  1.00000"),
    ("$3.135 \\cdot 10^{-5} \\pm 2.1 \\cdot 10^{-7}$", "s10_shift", "estimate 3.1354e-05 +- 2.1e-07"),
    ("against $3.167 \\cdot 10^{-5}$", "s10_shift", "the truth 3.1671e-05"),
    ("Scale 0.3 gives $0.40 \\pm 0.04$", "s11_narrow", "0.4042 +- 0.0438"),
    ("scale 0.1 gives $0.025 \\pm 0.004$", "s11_narrow", "0.0253 +- 0.0039"),
    ("$1.0000 \\pm 0.0022$", "s11_narrow", "1.0000 +- 0.0022"),
    ("Ten thousand samples give 0, with a standard error of 0. A hundred thousand give 3 hits", "s09_rare",
     "N =    100000:   3 hits"),
    ("886 of 100\\,000 for scale 0.3, and 275 for 0.1. The wide proposal keeps 66\\,085", "s12_ess", "ESS      886 of 100000"),
    ("886 of 100\\,000 for scale 0.3, and 275 for 0.1. The wide proposal keeps 66\\,085", "s12_ess", "ESS      275 of"),
    ("886 of 100\\,000 for scale 0.3, and 275 for 0.1. The wide proposal keeps 66\\,085", "s12_ess", "ESS    66085 of"),
    ("0.84 and 0.36 are already a sign", "s12_ess", "mean weight 0.8377"),
    ("0.84 and 0.36 are already a sign", "s12_ess", "mean weight 0.3627"),
    ("The bias is 0.18 at $n = 5$ and 0.008 at $n = 100$", "s13_self_normalised", "0.1809"),
    ("The bias is 0.18 at $n = 5$ and 0.008 at $n = 100$", "s13_self_normalised", "0.0080"),
    ("covers 0.946 of the time. The narrow proposal's covers 0.166", "s14_coverage", "covered 0.946"),
    ("covers 0.946 of the time. The narrow proposal's covers 0.166", "s14_coverage", "covered 0.166"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
