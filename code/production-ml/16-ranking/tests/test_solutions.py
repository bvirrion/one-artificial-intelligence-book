"""Every numerical answer in the solutions file, recomputed. The exercise scripts are `reference`."""
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/production-ml/solutions/16-ranking.tex").read_text(encoding="utf8").split())
TEX = " ".join((ROOT / "parts/production-ml/16-ranking.tex").read_text(encoding="utf8").split())


def run(script: str) -> str:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "code"), "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                         check=True, env=env)
    return " ".join(out.stdout.split())


def test_arithmetic():
    assert round(0.034 / 0.010, 1) == 3.4 and round(math.sqrt(20), 1) == 4.5
    assert round(100 * 20_000 / 1e6) == 2 and round(100 * 20_000 / 7e6, 1) == 0.3
    assert round(0.7636 - 0.7465, 3) == 0.017
    assert round(1 - 1 / math.log2(3), 3) == 0.369 and round(1 / math.log2(10) - 1 / math.log2(11), 3) == 0.012
    assert round(100 * (0.6933 - 0.6917), 2) == 0.16
    assert round(2413 / 1350, 2) == 1.79 and round(4809 / 3126, 2) == 1.54 and round(6088 / 3193, 2) == 1.91
    assert round(7938 / 2925, 2) == 2.71 and round(3126 / 1350, 1) == 2.3 and round(4809 / 2413, 1) == 2.0
    assert max(abs(a - 1 / k) for k, a in enumerate((1, .495, .329, .255, .190, .158, .136, .117, .108, .097), 1)) \
        <= 0.010 + 1e-9
    assert round(30 ** 1.5, 1) == 164.3 and round(21 ** 1.5, 2) == 96.23 and round(21.5 ** 1.5, 1) == 99.7
    assert 22 ** 1.5 > 100 > 21 ** 1.5
    assert round(math.sqrt(0.0263 ** 2 + 0.1008 ** 2), 4) == 0.1042
    assert round(0.1431 / math.sqrt(300), 4) == 0.0083 and round(0.0499 / math.sqrt(300), 4) == 0.0029
    assert round(0.1431 / math.sqrt(10), 4) == 0.0453 and round(0.1008 / math.sqrt(10), 4) == 0.0319
    assert round(0.0499 / math.sqrt(10), 3) == 0.016
    assert round(math.sqrt(0.0046 ** 2 + (0.0413 / math.sqrt(10)) ** 2), 3) == 0.014
    r = 0.0413 / 0.0499
    s = 0.0046 / math.sqrt(1 - r * r)
    assert round(s, 4) == 0.0082 and round(2000 * (0.0499 / s) ** 2, -3) == 74_000
    assert round(0.7654 - 0.6694, 3) == 0.096 and round(27_131 / 20) == 1357
    for phrase in ("$1 - 1/\\log_2 3 = 0.369$", "$1/\\log_2 10 - 1/\\log_2 11 = 0.012$", "0.16 of a point",
                   "a ratio of 1.79", "$30^{1.5} = 164.3$", "$21^{1.5} = 96.23$", "$21.5^{1.5} = 99.7$",
                   "$\\sqrt{0.0263^2 + 0.1008^2} = 0.1042$", "$0.1431/\\sqrt{300} = 0.0083$",
                   "$0.0499/\\sqrt{300} = 0.0029$", "$0.0499/\\sqrt{10} = 0.016$",
                   "$\\sqrt{0.0046^2 + (0.0413/\\sqrt{10})^2} = 0.014$", "falls to 0.0082, near 74\\,000 pages",
                   "against $1/\\sqrt{10}$ predictions of 0.0453 and 0.0319", "falls by 3.4", "$\\sqrt{20} = 4.5$",
                   "a spread of 0.017", "2\\,\\% of one day", "0.3\\,\\% of the traffic", "cost 0.096 of nDCG",
                   "2.3 times as many (1\\,350 to 3\\,126)", "twice as many sessions (2\\,413 to 4\\,809)"):
        assert phrase in SOL, phrase
    assert "the advantage grows to 2.7" in TEX


@pytest.mark.reference
def test_scripts():
    expect = {
        "gain_form.py": ["random order 0.6361 0.6031 0.4871", "today's ranker 0.6674 0.6385 0.5212",
                         "logged clicks 0.6619 0.6337 0.5184", "logged clicks, IPW 0.7514 0.7388 0.6269",
                         "true utility 1.0000 1.0000 1.0000"],
        "lambdamart_labels.py": ["click 3 0.6945", "click 10 0.6941", "purchase 3 0.7560", "purchase 10 0.7577"],
        "swap_size.py": ["1,000 0.064 0.034 0.7583", "2,000 0.053 0.024 0.7465", "5,000 0.039 0.022 0.7636",
                         "20,000 0.023 0.010 0.7514"],
        "wrong_eta.py": ["0.0 1.0 0.6619", "0.5 3.2 0.6964", "1.0 10.0 0.7522", "1.5 31.6 0.7628",
                         "2.0 100.0 0.7433"],
        "position_feature.py": ["2 to 10: -1.25 -1.79 -2.10 -2.43 -2.63 -2.80 -2.97 -3.04 -3.16",
                                "without the position 0.61, with it 0.05", "position as a feature 0.7784",
                                "logged clicks, IPW 0.7514"],
        "heavy_users.py": ["all 1 1,350 2,413 1.79", "all 0.5 3,126 4,809 1.54", "Beta(4, 4) 3,193 6,088 1.91",
                           "Beta(0.5, 0.5) 2,925 7,938 2.71"],
        "lambda_weights.py": ["nDCG at 10 0.6933"],
        "pbm_fit.py": ["click model 1.000 0.495 0.329 0.255 0.190 0.158 0.136 0.117 0.108 0.097",
                       "the click model's appeal 0.7753, IPW with the swap estimate 0.7514",
                       "IPW with the click model's examination 0.7552"],
        "unbiasing.py": ["27,131 clicks on 20,000 pages of 30", "click rate 0.610 0.053 0.019 0.006 0.003",
                         "weighted rate 0.610 0.596 0.604 0.572 0.460",
                         "None 0 0.120 0.7654 0.7478 +- 0.0254", "100 735 0.084 0.7483 0.7406 +- 0.0252",
                         "30 3,280 0.039 0.6937 0.6956 +- 0.0113", "10 6,767 0.023 0.6694 0.6706 +- 0.0069",
                         "3 10,613 0.014 0.6534 0.6541 +- 0.0053", "1 14,925 0.010 0.6424 0.6414 +- 0.0042"],
    }
    for script, frags in expect.items():
        out = run(script)
        for frag in frags:
            assert frag in out, (script, frag)
