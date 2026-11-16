"""Every numerical answer in the solutions file, recomputed. Scripts that train a model are `reference`."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/production-ml/solutions/09-continual-learning.tex").read_text(encoding="utf8").split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True, check=True)
    return " ".join(out.stdout.split())


def test_arithmetic():
    assert round(29 * 105.947) == 3072 and round(29 * 105.947 / 116, 2) == 26.49
    assert round(7 * 105.947) == 742 and round(7 * 105.947 / 14, 2) == 52.97
    assert round(22 * 105.947) == 2331 and round(22 * 105.947 / 102, 2) == 22.85
    assert round(90 / math.log(2), 1) == 129.8 and round(30 / math.log(2), 1) == 43.3
    assert round(2 * 90 / math.log(2)) == 260 and round(2 * 30 / math.log(2)) == 87
    ages = [(7, 5), (7, 27), (7, 55), (9, 77), (15, 92), (15, 98), (30, 99.5)]
    share0 = sum(n * s for n, s in ages) / 90
    assert sum(n for n, _ in ages) == 90 and round(share0) == 79 and round(0.92 * share0) == 73
    ages14 = [(7, 55), (9, 77), (15, 92), (15, 98), (44, 99.7)]
    share14 = sum(n * s for n, s in ages14) / 90
    assert sum(n for n, _ in ages14) == 90 and round(share14) == 92 and round(0.92 * share14) == 85
    assert 92 - 86 == 6 and 86 - 74 == 12
    assert (748 - 684, 787 - 728, 737 - 686) == (64, 59, 51) and (684 - 683, 728 - 703, 686 - 705) == (1, 25, -19)
    m, d = 295.905, 43.559
    totals = [round(a * m + b * d) for a, b in ((847, 880), (835, 872), (824, 991), (817, 1144), (865, 1211))]
    assert totals == [288963, 285064, 286993, 291586, 308708] and totals[3] - totals[1] == 6522
    assert round(1 / 10.2, 3) == 0.098 and 1 - 9.2 == -8.2 and round(100 * 0.092, 1) == 9.2
    assert f"{(1 / 10.2) ** 10:.1e}" == "8.2e-11" and f"{8.2 ** 10:.2e}" == "1.37e+09"
    assert round(0.0136 / 0.006, 1) == 2.3
    assert round(0.64 * 30, 1) == 19.2 and round(19.2 * 0.867, 1) == 16.6
    assert round(math.sqrt(2000 * 500 / (867 * 0.64))) == 42  # 42.4 with the unrounded g, printed by the script
    assert round(2 * math.sqrt(2000 * 500 / (867 * 0.64))) == 85 and round(math.sqrt(2000 * 500 / (867 * 0.64 * 2)), 1) == 30.0
    assert 153893 - 153310 == 583 and 155910 - 153310 == 2600
    assert round(583 / 153310, 3) == 0.004 and round(2600 / 153310, 3) == 0.017
    assert round(math.sqrt(2000 * 500 / (867 * 1.7))) == 26
    assert (0.5 + 2) / 2 == 1.25
    variable = 2 * math.sqrt(500 * 867 * 0.64 / 2000)
    assert round(variable, 2) == 23.56 and round(variable * 240) == 5653 and round(0.25 * variable * 240) == 1413
    assert 157550 - 153310 == 4240 and 159898 - 153310 == 6588
    for phrase in ("\\$26.49", "\\$52.97", "\\$22.85", "129.8 days", "\\$288\\,963", "\\$6\\,522", "$8.2^{10} = 1.37",
                   "= 42.4$ days", "\\$1\\,413", "\\$4\\,240 to \\$6\\,588"):
        assert phrase in SOL, phrase


@pytest.mark.reference
def test_scripts():
    expect = {
        "label_age.py": ["frauds charged back: 92% of all frauds", "0 0%", "7 11%", "14 43%", "21 68%", "30 86%",
                         "45 97%", "60 99%"],
        "step_size.py": ["days 180-539 295,905, second December 43,559", "0.01 847 880", "0.10 835 872",
                         "0.30 824 991", "1.00 817 1144", "3.00 865 1211"],
        "uniform_anchor.py": ["none 1144 771 1.37", "Fisher, strength 1 875 776 1.08",
                              "even, the same total 1 872 780 0.79", "Fisher, strength 10 847 787 0.63",
                              "even, the same total 10 844 785 0.51"],
        "quiet_trigger.py": ["every 30 days 8 748", "trigger at 2.0 sd 6 743", "trigger at 1.5 sd 7 745"],
        "cadence_seeds.py": ["0 748 684 683", "1 787 728 703", "2 737 686 705"],
        "cadence_cost.py": ["g = 0.64", "0- 29 days: mean excess 25.4", "30- 59 days: mean excess 52.3",
                            "60- 89 days: mean excess 51.6", "90-119 days: mean excess 46.0", "n = 867",
                            "= 42.4 days", "21 12 147,310 6,000 153,310", "30 8 149,893 4,000 153,893",
                            "45 6 152,910 3,000 155,910", "60 4 155,550 2,000 157,550",
                            "120 2 158,898 1,000 159,898"],
    }
    for script, frags in expect.items():
        out = run(script)
        for frag in frags:
            assert frag in out, (script, frag)
