"""Every numerical answer in the solutions file, recomputed. Scripts that train a model are `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/production-ml/solutions/04-labels-and-data-quality.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True, check=True)
    return " ".join(out.stdout.split())


def test_arithmetic():
    # Exercise 1
    assert round(0.0008 / 0.0244, 3) == 0.033 and round(0.0040 / 0.2364, 4) == 0.0169
    assert round(0.0079 / 0.5088, 4) == 0.0155 and round(1 / 0.0244) == 41 and round(math.sqrt(4)) == 2
    # Exercise 2
    po, pa, pb = (30 + 340) / 400, 48 / 400, 42 / 400
    pe = pa * pb + (1 - pa) * (1 - pb)
    assert po == 0.925 and pa == 0.12 and pb == 0.105 and round(pe, 4) == 0.8002
    assert round((po - pe) / (1 - pe), 2) == 0.62 and 30 + 18 + 12 == 60
    # Exercise 8
    lam = 0.0005 ** 2 / 0.0755 + 0.0005 ** 2 / 0.2756
    assert f"{lam:.1e}" == "4.2e-06" and round(lam * 1e6) == 4 and round(lam * 1e7) == 42
    assert round(math.sqrt(0.28 * 0.72 / 800) * 100, 1) == 1.6
    # Problem
    assert round(0.917 * (1 - 18.5 / 60), 3) == 0.634 and round(1 - 18.5 / 60, 3) == 0.692
    assert round(90.5 - 63.7, 1) == 26.8 and round(0.0692 - 0.0613, 4) == 0.0079
    assert round(91.9 - 90.5, 1) == 1.4 and round(0.0637 - 0.0613, 4) == 0.0024
    b = (0.0637 - 0.0613) / 60
    assert f"{b:.1e}" == "4.0e-05" and round(21 * b, 5) == 0.00084
    a = (0.0692 - 0.0616 + 21 * b) / (0.874 - 0.637)
    assert round(0.874 - 0.637, 3) == 0.237 and round(a, 4) == 0.0356
    x = 4.0e-5 * 60 / (0.917 * 0.0356)
    assert round(0.917 * 0.0356, 4) == 0.0326 and round(x, 4) == 0.0735 and round(1 - x, 3) == 0.926
    assert round(30 + 15 * (0.926 - 0.828) / (0.954 - 0.828), 1) == 41.7
    assert round(0.06275 - 0.06131, 4) == 0.0014 and round(15 * 4.0e-5, 4) == 0.0006
    assert round(1 - 3 * 0.0735, 2) == 0.78 and round(14 + 16 * (0.78 - 0.387) / (0.828 - 0.387)) == 28
    for v in ("0.62", "41.7", "0.0356", "26.8", "63.4\\,\\%", "4.2 \\times 10^{-6}"):
        assert v in SOL, v


def test_fast_scripts():
    cb = run("correct_by_age.py")
    for frag in ("0 0.0008 0.0210 0.0244 4 0.0308", "1 0.0040 0.0154 0.2364 21 0.0170",
                 "2 0.0079 0.0146 0.5088 42 0.0156"):
        assert frag in cb, frag
    ft = run("faults.py")
    for frag in ("cents 823 rows: amount: range [467, 47030]", "dropped_join 823 rows: account_age_days: range [-1,",
                 "null_feature 823 rows: card_age_days: 100.0% missing",
                 "renamed_category 823 rows: category: unknown values ['electronic']", "duplicates 857 rows: valid",
                 "duplicate order ids on the duplicated day: 34"):
        assert frag in ft, frag
    tm = run("find_team.py")
    for frag in ("21 digital 366 228 0.62 32.37", "22 digital 379 160 0.42 20.18", "34 electronics 233 33 0.14 5.54",
                 "cells audited: 175; above z = 4: 3"):
        assert frag in tm, frag
    ds = run("distance.py")
    for frag in ("ordinary days 90: chi-squared fires 0, d-infinity fires 0",
                 "December days 35: chi-squared fires 31, d-infinity fires 31",
                 "100,000 orders, shift of 0.05 points: chi-squared fires 0/20",
                 "1,000,000 orders, shift of 0.05 points: chi-squared fires 1/20, d-infinity 0/20",
                 "10,000,000 orders, shift of 0.05 points: chi-squared fires 20/20, d-infinity 0/20"):
        assert frag in ds, frag


@pytest.mark.reference
def test_training_scripts():
    fr = run("flip_rate.py")
    for frag in ("flips 1%: wrong labels 2,192, flags 2,159, precision 73.9%, recall 72.8%",
                 "flips 3%: wrong labels 5,312, flags 4,590, precision 82.6%, recall 71.4%",
                 "flips 10%: wrong labels 16,713, flags 15,079, precision 75.5%, recall 68.1%",
                 "found 54.3%", "found 60.9%", "found 61.5%; base rate 11.66%"):
        assert frag in fr, frag
    cr = run("clean_retrain.py")
    for frag in ("chargebacks only : 161,204 rows, test AUC 0.868, mean score 1.83% (true 1.84%)",
                 "noisy : 161,204 rows, test AUC 0.850, mean score 3.12%",
                 "noisy, flags dropped : 158,971 rows, test AUC 0.867, mean score 2.17%",
                 "noisy, flags relabelled : 161,204 rows, test AUC 0.866, mean score 2.32%"):
        assert frag in cr, frag
    fh = run("fixed_horizon.py")
    for frag in ("horizon 14 days: frauds labelled 38.9%, test AUC 0.863, mean score 0.63%, first usable day 254",
                 "horizon 30 days: frauds labelled 78.6%, test AUC 0.868, mean score 1.50%",
                 "horizon 45 days: frauds labelled 88.8%, test AUC 0.866, mean score 1.74%",
                 "horizon 60 days: frauds labelled 91.2%, test AUC 0.867, mean score 1.82%, first usable day 300"):
        assert frag in fh, frag
    mt = run("maturity.py")
    for frag in ("frauds charged back 91.7%, mean delay 18.5 days", "0 63.7% 0.850 0.0692 1.02% 2.02%",
                 "21 87.4% 0.858 0.0616", "30 90.5% 0.863 0.0613", "45 92.1% 0.846 0.0628",
                 "90 91.9% 0.839 0.0637"):
        assert frag in mt, frag
