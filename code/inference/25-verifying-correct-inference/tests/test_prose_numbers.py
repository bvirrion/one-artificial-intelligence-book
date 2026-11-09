"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Every step of this chapter is exact; s04's digests depend on the kernels of the machine that captured them."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/25-verifying-correct-inference.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/inference/25-verifying-correct-inference"

CLAIMS = [
    ("its logits differ by up to $1.2 \\times 10^{-5}$", "s01_same", "cached, one token a call         False         True             1.2e-05"),
    ("The 8-bit weights differ by 0.31 and change the top token at 7 of 512", "s01_same", "3.1e-01     7 of 512"),
    ("The padded batch differs by 11 and changes the top token at 62", "s01_same", "1.1e+01    62 of 512"),
    ("all eight greedy prompts pass", "s01_same", "greedy tokens as plain decoding for 8 of 8"),
    ("are within $1.3 \\times 10^{-5}$ of float64", "s02_tolerance", "float32, one forward                                  1.3e-05"),
    ("moves a logit by $8.5 \\times 10^{-3}$, and changes no top token", "s02_tolerance", "8.5e-03     0 of 512"),
    ("the float16 cache, at $9.2 \\times 10^{-5}$, is caught", "s03_golden", "9.2e-05        False"),
    ("by at most $6.0 \\times 10^{-7}$ in a logit", "s04_other_kernels", "6.0e-07    True"),
    ("prompt~3's p-value is 0.81", "s05_chi2", "     3                    0.808"),
    ("the largest p-value $3.5 \\times 10^{-36}$", "s05_chi2", "3.49e-36"),
    ("its p-values between 0.03 and 0.37", "s05_chi2", "0.0312"),
    ("its p-values between 0.03 and 0.37", "s05_chi2", "0.366"),
    ("the draws it takes from 240 to 3\\,975 a side", "s06_power", "     2           0.202                          240"),
    ("the draws it takes from 240 to 3\\,975 a side", "s06_power", "     3           0.066                        3,975"),
    ("prompt~6, at 0.049, needs 1\\,739 draws", "s06_power", "     6           0.049                        1,739"),
    ("The simulated tests reach 84 to 94\\,\\%", "s06_power", "169 (84 %)"),
    ("The simulated tests reach 84 to 94\\,\\%", "s06_power", "189 (94 %)"),
    ("differs by 0.0065, which takes 562\\,755 draws", "s07_exact", "6.5e-03  5.3e-02               562,755"),
    ("the float16 cache's largest difference, 0.00081, takes 62 million", "s07_exact", "8.1e-04             over 10^9  61,975,933"),
    ("The correct rule fails three tests of 100", "s08_many", "correct rule                                3 of 100                        0 of 100"),
    ("the bug is still caught at 75 prompts of 100", "s08_many", "84 of 100                       75 of 100"),
    ("from a mean of 0.0014 in the first sixteen positions to 0.0022 in the last", "s09_drift", "112-127                         2.2e-03"),
    ("from a mean of 0.0014 in the first sixteen positions to 0.0022 in the last", "s09_drift", "  0- 15                         1.4e-03"),
    ("range from 2.35 to 2.80", "s10_probes", "2.3494"),
    ("range from 2.35 to 2.80", "s10_probes", "2.7975"),
    ("change the loss by 0.00005", "s10_probes", "loss -0.00005"),
    ("replica 2 is 0.18 away", "s10_probes", "1.8e-01   False"),
    ("the two differ in the last bits, $2.1 \\times 10^{-6}$", "s11_remote", "honest, cached                        True             2.1e-06      True"),
    ("moves the values by $5.5 \\times 10^{-4}$, and is rejected", "s11_remote", "5.5e-04     False"),
    ("and passes", "s11_remote", "samples at temperature 0.5            True             2.9e-06      True"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert round(8.5e-3 / 1.3e-5) == 654 and "a gap of about 650 times" in TEX
    assert round(1e-4 / 1.3e-5) == 8 and round(8.5e-3 / 1e-4) == 85
    assert 2 ** (52 - 23) == 2**29 and 2 ** (23 - 7) == 2**16
    assert 8 * 56 - 62 == 386 and "386 keep their top token" in TEX
    assert 4 * 528 == 2112 and "with 2\\,112 values" in TEX
    assert round(2.7975 - 2.3494, 2) == 0.45 and "differ by up to 0.45" in TEX


def test_figure_data():
    rows = list(csv.DictReader((FIG / "tolerance.csv").open()))
    assert len(rows) == 8 and float(rows[3]["max"]) == 8.5e-3 and float(rows[0]["max"]) == 1.3e-5
    power = list(csv.DictReader((FIG / "power.csv").open()))
    assert all(float(a["a"]) >= float(a["b"]) >= float(a["c"]) for a in power)
    drift = list(csv.DictReader((FIG / "drift.csv").open()))
    assert len(drift) == 8 and float(drift[-1]["half_mean"]) == 2.2e-3
