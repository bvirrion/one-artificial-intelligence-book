"""Every numerical answer in the solutions file, recomputed. Scripts that train a model are `reference`."""
import subprocess
import sys
from math import sqrt
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/production-ml/solutions/12-fairness-and-governance.tex").read_text(encoding="utf8").split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True, check=True)
    return " ".join(out.stdout.split())


def test_arithmetic():
    odds_b, odds_a = 0.03 / 0.97, 0.0181 / 0.9819
    fpr = odds_b * (1 - 0.7783) / 0.7783 * 0.5985
    assert round(100 * fpr, 3) == 0.527 and round(fpr / 0.00313, 2) == 1.68
    assert round(odds_b, 4) == 0.0309 and round(odds_a, 4) == 0.0184 and round(odds_b / odds_a, 2) == 1.68
    good = 1.96 ** 2 * 0.003 * 0.997 / 0.0005 ** 2
    assert round(good) == 45961 and round(good / 0.9764) == 47072
    assert round(100 * 1.96 * sqrt(0.7 * 0.3 / 60)) == 12
    assert 486 + 310 == 796 and 420 + 489 == 909
    assert round(100 * 486 / 796) == 61 and round(100 * 420 / 909) == 46
    assert round(1 / 0.0575) in (17, 18) and round(0.0575 / 0.0016) == 36
    assert 912 - 852 == 60 and 785 - 755 == 30 and round(1 / 1.32, 2) == 0.76
    for phrase in ("0.527\\,\\%", "$0.527/0.313 = 1.68$", "$0.0309/0.0184$", "= 45\\,961$ good orders",
                   "$45\\,961/0.9764 = 47\\,072$", "about $\\pm 12$ points", "486 of region B's 796 frauds are on new "
                   "accounts, 61\\,\\%, against 420 of region A's 909, 46\\,\\%", "$1/1.32 = 0.76$",
                   "equal true-positive rates cost \\$30 above the cheapest"):
        assert phrase in SOL, phrase


@pytest.mark.reference
def test_scripts():
    expect = {
        "equal_opportunity.py": ["equal FPR: A 0.28, B 0.33: cost per 1,000 761",
                                 "B block 1.87% FPR 0.26% TPR 68.3% precision 86.2%",
                                 "validation FPR: A 0.238%, B 0.238%"],
        "proxy_search.py": ["amount 0.503", "card_age_days 0.500", "postcode 0.969",
                            "all 10 inputs but region, one model: 0.502"],
        "base_rate_shift.py": ["as generated 2.36% 0.30% 68.8% 84.6% -0.0006",
                               "half the good orders 4.67% 0.30% 68.8% 91.9% -0.0092"],
        "retrain_per_region.py": ["one model a region, thresholds A 0.14, B 0.44: cost per 1,000 830",
                                  "A block 1.87% FPR 0.79% TPR 60.7% precision 58.5%",
                                  "B block 1.78% FPR 0.18% TPR 67.8% precision 90.0%"],
        "intersection.py": ["A, new accounts 1,659 420 5.73% [4.46%, 6.89%] 94.5%",
                            "A, old accounts 48,699 489 0.17% [0.13%, 0.21%] 30.1%",
                            "B, new accounts 1,368 486 5.78% [4.42%, 7.33%] 93.6%",
                            "B, old accounts 32,316 310 0.15% [0.11%, 0.19%] 30.0%"],
        "deterministic_odds.py": ["validation gaps: FPR 0.051%, TPR 13.6%",
                                  "TPR within 1%: 3 pairs, cheapest A 0.68, B 0.95, validation cost 1112",
                                  "on test, A 0.68, B 0.95: cost per 1,000 1026",
                                  "A block 1.07% FPR 0.10% TPR 53.6%", "B block 1.03% FPR 0.01% TPR 43.0%",
                                  "TPR within 2%: 13 pairs", "TPR within 5%: 83 pairs, cheapest A 0.65, B 0.925",
                                  "on test, A 0.65, B 0.925: cost per 1,000 965",
                                  "TPR 53.9%", "TPR 47.5%"],
        "frontier.py": ["one threshold 0.28: cost 761; gaps FPR -0.01, TPR +9.0, precision +6.7 points",
                        "cheapest pair, no constraint: A 0.335, B 0.215, cost 755",
                        "FPR 6,883 0.335 0.335 756 A: FPR 0.255%, TPR 59.1%",
                        "TPR 3,366 0.175 0.575 785 A: FPR 0.544%, TPR 62.6%",
                        "precision 5,039 0.335 0.215 755",
                        "FPR and precision 1,889 0.485 0.405 771 A: FPR 0.162%",
                        "FPR and TPR 239 0.615 0.860 852 A: FPR 0.111%",
                        "TPR and precision 7 0.845 0.910 990 A: FPR 0.051%, TPR 49.0%",
                        "FPR and TPR and precision 7 0.845 0.910 990",
                        "FPR within 50% 7", "FPR within 20% 3", "FPR within 10% no pair"],
    }
    for script, frags in expect.items():
        out = run(script)
        for frag in frags:
            assert frag in out, (script, frag)
