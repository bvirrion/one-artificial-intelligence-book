"""Every numerical answer in the solutions file, recomputed. Scripts that train a model are `reference`."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/production-ml/solutions/14-collaborative-filtering.tex").read_text(encoding="utf8").split())


def run(script: str) -> str:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "code"), "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                         check=True, env=env)
    return " ".join(out.stdout.split())


def test_arithmetic():
    assert 5000 * 2000 * 8 == 80_000_000 and 83006 * 12 == 996_072 and 5001 * 4 == 20_004
    assert 996_072 + 20_004 == 1_016_076 and round(83006 / 5000, 1) == 16.6
    big = 16.6 * 10 ** 7 * 12 + (10 ** 7 + 1) * 4
    assert round(big / 1e9, 2) == 2.03 and 10 ** 13 * 8 == 80e12
    assert 256 * 83006 == 21_249_536 and round(5000 * 16 ** 3 / 3) == 6_826_667
    assert round((21_249_536 + 6_826_667) / 1e6, 1) == 28.1 and round(2_560_000_000 / 28_076_203) == 91
    assert round(2000 / (16.6 + 16 / 3)) == 91
    lead = [0.1733 - 0.1137, 0.2460 - 0.1812, 0.3311 - 0.2645, 0.4246 - 0.3590]
    assert [round(100 * x, 1) for x in lead] == [6.0, 6.5, 6.7, 6.6]
    assert [round(a / b, 2) for a, b in ((0.1733, 0.1137), (0.2460, 0.1812), (0.3311, 0.2645), (0.4246, 0.3590))] \
        == [1.52, 1.36, 1.25, 1.18]
    util = [0.2840 / 0.1190, 0.2559 / 0.1109, 0.2316 / 0.0974, 0.2143 / 0.0920]
    assert 2.30 <= min(util) and max(util) <= 2.39
    r = np.arange(1, 2001)
    shares = [round(100 * (r[:k] ** -a).sum() / (r ** -a).sum(), 1) for a, k in
              ((0.6, 20), (0.8, 20), (1.0, 20), (1.2, 20), (0.8, 5), (0.8, 50))]
    assert shares == [12.7, 25.6, 44.0, 63.6, 14.1, 35.4]
    assert round(0.4262 / 0.1109, 1) == 3.8
    for phrase in ("= 996\\,072 + 20\\,004 = 1\\,016\\,076$", "$16.6/10^6 = 0.00166\\,\\%$", "$1.66 \\times 10^8$",
                   "$256 \\times 83\\,006 = 21\\,249\\,536$", "$5\\,000 \\times 16^3/3 = 6\\,826\\,667$",
                   "$2\\,000/(16.6 + 5.3) = 91$", "6.0, 6.5, 6.7 and 6.6 points", "1.52, 1.36, 1.25 and 1.18",
                   "12.7\\,\\%, 25.6\\,\\%, 44.0\\,\\% and 63.6\\,\\%", "14.1\\,\\% at $k = 5$ and 35.4\\,\\% at $k = 50$",
                   "between 2.31 and 2.39"):
        assert phrase in SOL, phrase


@pytest.mark.reference
def test_scripts():
    expect = {
        "confidence_sweep.py": ["0 0.1807 0.1295 100%", "1 0.2603 0.2090 95%", "10 0.2460 0.2559 75%",
                                "40 0.2339 0.2505 68%", "100 0.2024 0.2496 59%"],
        "factors_sweep.py": ["2 0.2219 0.1672 100%", "8 0.2615 0.2461 83%", "64 0.2206 0.2609 63%"],
        "global_split.py": ["4,066 users with a new item on days 100-119", "popularity, all days recall at 20 0.1695",
                            "popularity, last 14 days recall at 20 0.1749", "als, 16 recall at 20 0.2300"],
        "item_knn.py": ["item neighbours 0.2635 0.2461 82%", "co-view counts 0.2445 0.1851 98%"],
        "purchases_only.py": ["26,649 purchases against 96,313 views; 22,675 pairs",
                              "trained on purchases recall at 20 0.1889, true utility 0.2687, top 100 56%"],
        "popularity_wall.py": ["0.6 15.1% 11.0% 0.1137 0.1733 0.1190 0.2840", "0.8 27.3% 16.7% 0.1812 0.2460",
                               "1.0 43.6% 24.3% 0.2645 0.3311 0.0974 0.2316", "1.2 60.2% 33.1% 0.3590 0.4246"],
    }
    for script, frags in expect.items():
        out = run(script)
        for frag in frags:
            assert frag in out, (script, frag)
