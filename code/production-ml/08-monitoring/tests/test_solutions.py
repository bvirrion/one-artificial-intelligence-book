"""Every numerical answer in the solutions file, recomputed. Scripts that train a model are `reference`."""
import math
import subprocess
import sys
from pathlib import Path

import pytest
from scipy.stats import norm

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/production-ml/solutions/08-monitoring.tex").read_text(encoding="utf8").split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True, check=True)
    return " ".join(out.stdout.split())


def test_arithmetic():
    assert 301 - 31 == 270 and 330 - 60 == 270 and len(range(270, 285)) == 15
    assert round(1 + 0.3 * 215 / 365, 4) == 1.1767 and round(690 * (1 + 0.3 * 215 / 365), 1) == 811.9
    assert round(690 * (1 + 0.3 * 215 / 365) * 1.02) == 828 and round(1 + 0.3 * 257 / 365, 4) == 1.2112 and round(690 * 1.2112, 1) == 835.7
    assert round(690 * (1 + 0.3 * 257 / 365) * 1.02) == 852 and round(690 * 0.3 / 365, 1) == 0.6
    assert round(((845.1 / (690 * 1.02)) - 1) * 365 / 0.3) == 244
    assert round((546.2 + 845.1) / 2, 2) == 695.65 and round((845.1 - 546.2) / 4, 1) == 74.7
    assert round(math.sqrt(696), 1) == 26.4 and round(74.7 ** 2) == 5580 and round(696 / 5580, 2) == 0.12
    assert round(26.4 / 74.7, 2) == 0.35
    p = 2 * (1 - norm.cdf(2))
    assert round(p, 4) == 0.0455 and round(1 - (1 - 0.0455) ** 12, 3) == 0.428 and round(30 * 0.428) == 13
    assert round(12 * 0.0455 * 30, 1) == 16.4
    for k, z in ((1, 1.47), (2, 1.80), (3, 1.98), (12, 2.51)):
        assert round(norm.ppf(1 - 1 / (14 * k)), 2) == z
    assert round(2.10 * math.sqrt(2), 2) == 2.97 and round(2.10 * 2, 2) == 4.20
    pool = (0.0078 * 2220 + 0.0159 * 1110) / 3330
    assert round(0.0078 * 2220, 1) == 17.3 and round(0.0159 * 1110, 1) == 17.6 and round(pool, 4) == 0.0105
    se = math.sqrt(pool * (1 - pool) * (1 / 2220 + 1 / 1110))
    assert round(se, 5) == 0.00375 and round(0.0081 / se, 2) == 2.16 and round(0.0081 / 0.00375, 2) == 2.16
    assert round((3.28 / 2.16) ** 2, 1) == 2.3 and round(5 * (3.28 / 2.16) ** 2, 1) == 11.5
    assert round(0.115 * 740) == 85 and round(37 * 90 / 0.05 / 90) == 740
    assert 7 * 1000 + 1410 == 8410 and 1500 + 2821 == 4321 and 1000 + 2821 == 3821
    assert round(1400 + 1410 / 4) == 1752 and round(200 + 2821 / 4) == 905 and math.floor(3526 / 4) == 881
    assert round(3021 / 2810 - 1, 3) == 0.075 and round(3486 / 2810 - 1, 2) == 0.24
    assert 1400 + 45 * 705 == 33125 and 1 / (1 + 7) == 0.125 and 1 / (1 + 1.5) == 0.4
    for v in ("811.9", "835.7", "695.7", "26.4", "5\\,580", "0.428", "16.4", "1.47", "2.51", "2.16",
              "11.5\\,\\%", "\\$8\\,410", "\\$4\\,321", "\\$3\\,821", "\\$1\\,752", "\\$905", "\\$881",
              "\\$33\\,125", "7.5\\,\\%", "0.125"):
        assert v in SOL, v


@pytest.mark.reference
def test_scripts():
    expect = {
        "review_band.py": ["0.01 61.2 64.3 4.0% 6.1% 22% 55%", "0.02 25.6 27.7 6.2% 6.6% 28% 69%",
                           "0.05 8.4 8.4 10.3% 8.3% 33% 77%", "0.10 3.3 2.7 15.3% 10.0% 36% 80%"],
        "audit_size.py": ["normal 0.78%, incident 1.59%", "1% 7 18% 0.90", "2% 15 25% 1.27", "5% 37 55% 2.10",
                          "10% 73 82% 2.91", "20% 146 99% 4.26"],
        "matured_age.py": ["7 0.861 +- 0.010 over 13 checks 0.830 295", "15 0.863 +- 0.016 over 15 checks 0.814 305",
                           "30 0.866 +- 0.016 over 18 checks 0.817 320"],
        "window_length.py": ["seed 0, 1 days: false pages 2, first page on day 270",
                             "seed 0, 3 days: false pages 2, first page on day 271",
                             "seed 0, 7 days: false pages 1, first page on day 274",
                             "seed 0, 14 days: false pages 0, first page on day 277",
                             "seed 0, 28 days: false pages 2, first page on day 275",
                             "seed 1, 1 days: false pages 5, first page on day 271",
                             "seed 1, 3 days: false pages 4, first page on day 271",
                             "seed 1, 7 days: false pages 3, first page on day 275",
                             "seed 1, 14 days: false pages 6, first page on day 276",
                             "seed 1, 28 days: false pages 5, first page on day 278"],
        "other_incidents.py": ["concept (the chapter's) 2 274 $612 $1,194", "fraud wave x2 4 272 $673 $1,004",
                               "device mix 4 288 $601 $455", "coupon campaign 0 - $626 $590",
                               "fraud ring, 14 days 2 272 $659 $525", "card testing, 14 days 2 270 $607 $732"],
        "alert_trust.py": ["a missed day costs $705", "1.00 11.0 2.0 $3,610 = $2,200 + $1,410",
                           "1.25 7.0 2.0 $2,810 = $1,400 + $1,410", "1.50 5.0 2.7 $2,881",
                           "1.75 4.5 3.7 $3,486", "2.00 1.5 4.0 $3,121 = $300 + $2,821",
                           "2.25 1.0 4.0 $3,021 = $200 + $2,821", "2.50 0.0 5.0 $3,526",
                           "3.50 0.0 16.3 $11,518", "cheapest z 1.25"],
    }
    for script, frags in expect.items():
        out = run(script)
        for frag in frags:
            assert frag in out, (script, frag)
    for v in ("61.2", "64.3", "4.0\\,\\%", "6.1\\,\\%", "15.3\\,\\%", "10.0\\,\\%", "55\\,\\%", "80\\,\\%",
              "18\\,\\%", "82\\,\\%", "99\\,\\%", "0.90", "4.26", "0.861", "0.830", "\\$1\\,004", "\\$455",
              "\\$525", "\\$732", "\\$705", "\\$2\\,810", "\\$3\\,486", "16.3"):
        assert v in SOL, v
