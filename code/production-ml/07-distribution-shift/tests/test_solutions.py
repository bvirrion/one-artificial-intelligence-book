"""Every numerical answer in the solutions file, recomputed. Scripts that train a model are `reference`."""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/production-ml/solutions/07-distribution-shift.tex").read_text(encoding="utf8").split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True, check=True)
    return " ".join(out.stdout.split())


def test_arithmetic():
    assert round(math.sqrt(1 / 41737 + 1 / 44870), 4) == 0.0068 and round(1.63 * 0.0068, 4) == 0.0111
    assert round(math.sqrt(1 / 41737 + 1 / 750), 4) == 0.0368 and round(1.63 * 0.0368, 4) == 0.0600
    C = np.array([[0.97628, 0.00812], [0.00319, 0.01241]])
    det = 0.97628 * 0.01241 - 0.00812 * 0.00319
    w1 = (0.97628 * 0.0435 - 0.00319 * 0.9565) / det
    assert round(det, 7) == 0.0120897 and round(0.97628 * 0.0435 - 0.00319 * 0.9565, 7) == 0.0394169
    assert round(w1, 4) == 3.2604 and round((0.9565 - 0.00812 * w1) / 0.97628, 4) == 0.9526
    assert round(0.00812 + 0.01241, 5) == 0.02053 and round(w1 * 0.02053, 4) == 0.0669
    assert np.allclose(np.linalg.solve(C, [0.9565, 0.0435]), [0.9526, 3.2604], atol=1e-4)
    assert round(9 * 2 / 200, 4) == 0.09 and round(9 * 2 / 800, 4) == 0.0225
    assert round((0.0670 - 0.0205) / 0.0211, 1) == 2.2 and round(0.0670 / 0.0584 - 1, 2) == 0.15
    assert 946 - 684 == 262 and 946 - 528 == 418 and round(262 / 418, 2) == 0.63
    assert round(0.05 * 60) == 3 and round(math.sqrt(7), 1) == 2.6
    assert round(750 * 0.0435) == 33 and round(750 * 0.0156) == 12 and round(750 * 0.0063) == 5
    assert round((33 - 12) / math.sqrt(11.7)) == 6 and round((12 - 5) / math.sqrt(11.7)) == 2
    assert round(1 - 0.95 ** 50, 2) == 0.92 and 50 * 0.05 == 2.5
    for v in ("0.0111", "0.0600", "3.2604", "0.9526", "0.02053", "\\$262", "\\$418", "63\\,\\%", "92\\,\\%"):
        assert v in SOL, v


@pytest.mark.reference
def test_scripts():
    expect = {
        "psi_noise.py": ["200 0.0916 0.2445 0.1600", "800 0.0226 0.0509 0.0726", "5,000 0.0038 0.0081 0.0346",
                         "20,000 0.0009 0.0021 0.0151", "device: PSI 0.702"],
        "score_test.py": ["none 5 of 30", "covariate 30 of 30", "label 0 of 30", "concept 4 of 30",
                          "harmless 11 of 30", "0.0423"],
        "bbse_window.py": ["true fraud rate, days 240-299: 0.0584", "1 60 0.0670 0.0211", "3 20 0.0670 0.0136",
                           "7 8 0.0656 0.0071", "15 4 0.0668 0.0072", "30 2 0.0668 0.0025"],
        "importance_weights.py": ["mean 0.952, largest 10.3; effective sample 29,135 of 41,737",
                                  "unweighted: $946", "reweighted: $684", "true: $528",
                                  "app reference 0.349, reweighted 0.499, now 0.496",
                                  "mobile reference 0.298, reweighted 0.449, now 0.453",
                                  "desktop reference 0.353, reweighted 0.052, now 0.051"],
        "concept_strength.py": ["0.00 0.911 866 0.0210 0.0217 +3.3% 0.543", "0.25 0.897 1,075 0.0215 0.0182 -15.5% 0.541",
                                "0.50 0.849 1,258 0.0204 0.0131 -35.8% 0.541",
                                "0.75 0.805 1,468 0.0192 0.0074 -61.2% 0.544",
                                "1.00 0.777 1,506 0.0189 0.0051 -72.9% 0.545"],
        "which_shift.py": ["reference: block rate 0.0156, fraud rate 0.0205, matured-label AUC 0.870",
                           "none - account_age_days 0.022 0.543 0.0163, 0.0217 0.879",
                           "covariate amount, device device 0.702 0.676 0.0135, 0.0171 0.879",
                           "harmless coupon coupon 1.124 0.768 0.0164, 0.0219 0.879",
                           "label amount, new_device, ship_bill_mismatch, hour_local, category card_age_days 0.024 0.550 "
                           "0.0435, 0.0669 0.915",
                           "concept - account_age_days 0.023 0.545 0.0063, 0.0051 0.749",
                           "none A 33 C 41 D -", "covariate A 0 C 27 D -", "label A 20 C 6 D -",
                           "concept A 23 C 6 D 45"],
    }
    for script, frags in expect.items():
        out = run(script)
        for frag in frags:
            assert frag in out, (script, frag)
    for v in ("0.0916", "0.2445", "0.0509", "0.0038", "0.0081", "0.0009", "0.0021", "0.0211", "0.0136", "0.0071",
              "0.0072", "0.0025", "29\\,135", "\\$946", "\\$684", "\\$528", "0.499", "0.449", "0.052",
              "0.897", "0.849", "0.805", "\\$1\\,075", "\\$1\\,258", "\\$1\\,468", "-15.5", "-35.8", "-61.2", "-72.9",
              "0.702", "0.676", "1.124", "0.768", "0.0435", "0.0669", "0.915", "0.749", "0.870"):
        assert v in SOL, v
