"""Every numerical answer in the solutions file, recomputed or found in an exercise's
output. The exercise scripts are `reference`: they train the click model and rerun the
auctions."""
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = ROOT / "parts/production-ml/solutions/19-ads-and-auctions.tex"
SOL = " ".join(SOL.read_text(encoding="utf8").split())


def run(script: str) -> str:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "code"), "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises",
                         capture_output=True, text=True, check=True, env=env)
    return " ".join(out.stdout.split())


def test_arithmetic():
    # exercise 3: the predicted clicks a shift needs before z reaches -3
    assert math.isclose((1 - 1 / 1.2) * math.sqrt(324), 3) and round(1 / (1 - 1 / 1.2)) == 6
    assert round((3 / (1 - 1 / 1.1)) ** 2) == 1_089 and 29 * 20 == 580
    # exercise 4
    assert round(100 * (0.2811 - 0.2791) / 0.2811, 1) == 0.7
    assert round(3 / (1 + math.sqrt(400_000))) == 0 and round(1 + math.sqrt(400_000)) == 633
    assert round(3 / 633, 4) == 0.0047
    # exercise 7
    assert round(191.16 - 170.86, 2) == 20.30 and round(157.71 - 96.21, 2) == 61.50
    assert round(170.86 + 157.71, 2) == 328.57 and round(191.16 + 96.21, 2) == 287.37
    assert round(100 * 61.50 / 157.71) == 39 and round(191.9 - 133.9) == 58
    # the problem: order statistics, the equilibrium, the reserve
    for n in (2, 3, 5, 10):
        top, second = n / (n + 1), (n - 1) / (n + 1)
        assert math.isclose(n * (n - 1) * (1 / n - 1 / (n + 1)), second)
        assert math.isclose((n - 1) / n * top, second)

        def revenue(r, n=n):
            return (n - 1) / (n + 1) + r**n - 2 * n / (n + 1) * r ** (n + 1)

        grid = [i / 1000 for i in range(1001)]
        assert max(grid, key=revenue) == 0.5
        assert math.isclose(revenue(0.5) - revenue(0), 1 / ((n + 1) * 2**n))
    gains = [1 / ((n + 1) * 2**n) for n in (1, 2, 3, 5)]
    assert [round(g, 4) for g in gains] == [0.25, 0.0833, 0.0312, 0.0052]
    assert [1 / ((n + 1) * 2**n) for n in (1, 2, 3, 5)][3] == 1 / 192
    shares = [gains[i] / ((n - 1) / (n + 1)) for i, n in ((1, 2), (2, 3), (3, 5))]
    # 25 %, 6.25 % (printed 6.3 %) and 0.78 % (printed 0.8 %) of the revenue
    assert math.isclose(100 * shares[0], 25) and math.isclose(100 * shares[1], 6.25)
    assert round(100 * shares[2], 1) == 0.8


SCRIPTS = {
    "hash_bits.py": ["2^6 1,872 0.1991 0.6890 adv 7: 1.693",
                     "2^8 1,872 0.1955 0.7129 adv 24: 1.456",
                     "2^10 1,614 0.1945 0.7183 adv 6: 1.221",
                     "2^12 889 0.1945 0.7188 adv 24: 1.207",
                     "2^14 160 0.1945 0.7191 adv 22: 0.871",
                     "2^16 16 0.1944 0.7194 adv 24: 1.147",
                     "2^18 6 0.1943 0.7201 adv 6: 1.172"],
    "auc_blind.py": ["as fitted : log loss 0.1943, AUC 0.7199",
                     "all times 1.2 : log loss 0.1956, AUC 0.7199",
                     "adv 18 times 1.2 : log loss 0.1944, AUC 0.7193",
                     "same slots in 100.0% of searches, largest price change 8.88e-16",
                     "43.0% of searches have adv 18; of those, 22.4% change slots and "
                     "98.2% change a price"],
    "flag_shift.py": ["60,000 259.1 218 -2.55", "100,000 435.0 361 -3.55",
                      "10,000 43.6 34 -1.45 3.16 (adv 29)", "3.12 (adv 13)",
                      "first beyond -3 after 80,000 impressions"],
    "ftrl_rates.py": ["global 3.00 0.1992 0.1945 0.2811",
                      "per coordinate 0.10 0.1985 0.1941 0.2791"],
    "online_catchup.py": ["1 1.153 1.054", "2 1.261 1.114", "3 1.198 1.010",
                          "4 1.195 1.031"],
    "shading_n.py": ["2 0.403 0.400 0.3327 0.3331 0.3333",
                     "3 0.531 0.533 0.4997 0.5001 0.5000",
                     "4 0.600 0.600", "6 0.668 0.667", "10 0.720 0.720 0.8183 0.8183 0.8182"],
    "rank_by_bid.py": ["bid x pCTR : 191.9 clicks, revenue $170.86, surplus $157.71",
                       "bid alone : 133.9 clicks, revenue $191.16, surplus $96.21"],
    "gsp_eta.py": ["95.7% 0.0312", "88.6% 0.0210", "71.4% 0.0113", "42.4% 0.0040",
                   "16.1% 0.0005", "2.7% 0.0000"],
    "truth_revenue.py": ["1 0.0000 0.0000 0.0000 0.50 0.2497 0.2497 0.2500",
                         "2 0.3331 0.3333 0.3333 0.50 0.4163 0.0832 0.0833",
                         "3 0.5003 0.5003 0.5000 0.50 0.5318 0.0315 0.0312",
                         "5 0.6668 0.6669 0.6667 0.50 0.6720 0.0052 0.0052"],
}


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_scripts(script):
    out = run(script)
    for s in SCRIPTS[script]:
        assert s in out, (script, s)


def test_quoted():
    for s in ("0.1991 at $2^6$", "1.693 at $2^6$ and 1.456 at $2^8$", "after 80\\,000",
              "0.1992, test log loss 0.1945, one minus AUC 0.2811", "0.1985, 0.1941 and 0.2791",
              "1.153, 1.261, 1.198 and 1.195", "1.054, 1.114, 1.010 and 1.031",
              "0.403, 0.531, 0.600, 0.668 and 0.720", "133.9 clicks, \\$191.16 and \\$96.21",
              "95.7\\,\\%, 88.6\\,\\%, 71.4\\,\\%, 42.4\\,\\%, 16.1\\,\\% and 2.7\\,\\%",
              "0.2497, 0.0832, 0.0315 and 0.0052", "22.4\\,\\% of the 43.0\\,\\%",
              "6.3\\,\\% with three and 0.8\\,\\% with five"):
        assert s in SOL, s
