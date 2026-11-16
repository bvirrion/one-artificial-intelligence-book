"""Every numerical answer in the solutions file, recomputed. Scripts that train a model are `reference`."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/production-ml/solutions/10-debugging-production-failures.tex")
               .read_text(encoding="utf8").split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True, check=True)
    return " ".join(out.stdout.split())


def test_arithmetic():
    assert [math.ceil(math.log2(n)) for n in (12, 50, 200, 30, 4, 120)] == [4, 6, 8, 5, 2, 7]
    day = 1514 / 8
    assert day == 189.25 and 2 * day == 378.5 and 1514 - 2 * day == 1135.5 and 4 * 1514 == 6056
    assert 5703 - 5429 == 274 and round(274 / 5429, 3) == 0.050 and round(5429 / 5268 - 1, 3) == 0.031
    assert round(896.2 - 863.3, 1) == 32.9 and round(883.8 - 863.3, 1) == 20.5 and round(927.1 - 863.3, 1) == 63.8
    assert round(4 / 25 * 52, 1) == 8.3 and round(1 / 14 * 52, 1) == 3.7
    assert round(math.exp(1.32), 2) == 3.74 and round(6594 / 2665, 2) == 2.47
    assert round(1 - 0.95 ** 3.64, 3) == 0.170 and round(1 - 0.9 ** 3.60, 3) == 0.316
    maj = [3 * q * q - 2 * q ** 3 for q in (0.05, 0.10)]
    assert round(maj[0], 5) == 0.00725 and round(maj[1], 3) == 0.028
    assert round(1 - (1 - maj[0]) ** 3.65, 3) == 0.026 and round(1 - (1 - maj[1]) ** 3.65, 3) == 0.098
    assert round(1580 / 988 - 1, 2) == 0.60
    for phrase in ("\\$189.25", "\\$378.50", "\\$1\\,135.50", "\\$6\\,056", "5\\,703 orders against 5\\,429",
                   "\\$32.9 per 1\\,000", "\\$20.5", "= 8.3$ tickets", "3.7 a year", "17.0\\,\\% and 31.6\\,\\%",
                   "0.00725", "9.8\\,\\%", "after 4 replays"):
        assert phrase in SOL, phrase


@pytest.mark.reference
def test_scripts():
    expect = {
        "other_faults.py": ["no fault: 5,268 orders, mean score 0.0210, block rate 1.58%",
                            "null_feature, days 300-306: 5,429 orders",
                            "breaches: card_age_days; largest PSI card_age_days 8.28 mean score 0.6682, block rate 76.20%",
                            "breaches: category; largest PSI category 1.16 mean score 0.0206, block rate 1.71%",
                            "duplicates, days 300-306: 5,703 orders schema breaches: none; largest PSI card_age_days 0.01",
                            "mean score 0.0211, block rate 1.55%"],
        "deadline.py": ["3.0 5.3 13.1% 3283.0 3308.0 1016.7", "5.0 6.9 3.7% 1543.2 1549.7 927.1",
                        "10.0 11.9 3.2% 1442.2 1447.7 896.2", "20.0 21.7 1.9% 1247.6 1248.7 883.8",
                        "none 27.4 0.0% 863.3 863.3 863.3"],
        "noise_weeks.py": ["mean $4,552, sd $1,500", "twice the week before: 4 of 25", "12 before: 1 of 14"],
        "shap_cents.py": ["amount +1.254, account_age_days -0.043, category +0.025",
                          "all orders: card_age_days -0.018, hour_local -0.008, ship_bill_mismatch -0.007",
                          "matured frauds: card_age_days -0.971, new_device -0.292, ship_bill_mismatch -0.221"],
        "replay_noise.py": ["1.06 0.66 1.93 0.60 2.19 0.36 2.23 0.55 1.82 0.51 0.84", "10 of 11",
                            "sd of log ratio 0.66; two of them: x3.75; ticket 5: x2.47"],
        "replay_table.py": ["4 2 2.00 2", "12 4 3.66 4", "50 6 5.73 6", "200 8 7.71 8",
                            "q = 0.05, 1 replay a step 17.7% 3.64", "q = 0.05, 3 replays a step 2.6% 10.98",
                            "q = 0.10, 1 replay a step 32.1% 3.60", "q = 0.10, 3 replays a step 9.2% 10.94"],
    }
    for script, frags in expect.items():
        out = run(script)
        for frag in frags:
            assert frag in out, (script, frag)
