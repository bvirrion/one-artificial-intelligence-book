"""Every numerical answer in the solutions file, recomputed. Scripts that train a model are `reference`."""
import subprocess
import sys
from math import comb, exp
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/production-ml/solutions/13-project-inject-drift-and-catch-it.tex")
               .read_text(encoding="utf8").split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True, check=True)
    return " ".join(out.stdout.split())


def at_least(k, n, p):
    return 1 - sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k))


def test_arithmetic():
    assert round(1 - 0.917 ** 8, 2) == 0.50 and round(100 * (1 - 0.917 ** 9)) == 54
    assert [round(100 * (1 - 0.917 ** k)) for k in (2, 4, 15)] == [16, 29, 73]
    assert round(52 * 0.02, 2) == 1.04 and round(52 * 0.06, 2) == 3.12 and round(0.02 + 2 * 0.58, 2) == 1.18
    assert round(100 * 7 / 1517, 2) == 0.46 and round(100 * (1 - 0.95 ** 20)) == 64
    assert round(100 * at_least(3, 100, 0.05)) == 88 and round(100 * 26 / 40) == 65
    assert round(6.7 + 3 * 2.5, 1) == 14.2 and round(100 * (1 - 0.971 ** 4)) == 11
    n = 9 * 0.0067 * 0.9933 / 0.0030 ** 2
    assert round(n) == 6655 and 740 * 7 == 5180 and round(0.97 - 0.67, 2) == 0.30
    assert round(48 / 7, 1) == 6.9 and round(0.17 * 48 / 7, 2) == 1.17 and round(100 * (1 - exp(-1.17))) == 69
    assert 1358 - 648 == 710 and round((22618 - 6988) / 23) == 680
    assert 22618 - 11365 == 11253 and round(11253 / 1.04, -1) == 10820
    week = [0.17 * 200 + 6988 / 52, 16 + 9868 / 52, 12 + 9868 / 52, 4 + 11365 / 52, 22618 / 52]
    assert [round(w) for w in week] == [168, 206, 202, 223, 435]
    for phrase in ("= 1 - 0.917^{8} = 0.50$", "$1 - 0.917^9 = 54\\,\\%$", "$52 \\times 0.02 = 1.04$",
                   "$52 \\times 0.06 = 3.12$", "$0.02 + 2 \\times 0.58 = 1.18$", "7 of the 1\\,517 reads",
                   "$1 - 0.95^{20} = 64\\,\\%$", "$6.7 + 3 \\times 2.5 = 14.2$", "$1 - 0.971^4 = 11\\,\\%$",
                   "= 6\\,655$ audited orders", "$740 \\times 7 = 5\\,180$", "$0.17 \\times 6.9 = 1.17$",
                   "$1 - e^{-1.17} = 69\\,\\%$", "$(22\\,618 - 6\\,988)/23 = \\$680$", "$11\\,253/1.04 = \\$10\\,820$",
                   "$0.17 \\times 200 + 6\\,988/52 = \\$168$", "$0 + 435 = \\$435$"):
        assert phrase in SOL, phrase


@pytest.mark.reference
def test_scripts():
    expect = {
        "parity_sample.py": ["1% 0 of 40 (0.0%) 0 of 40 (0.2%) 0 of 40 (0.4%)",
                             "5% 26 of 40 (4.9%) 38 of 40 (5.2%) 40 of 40 (5.1%)",
                             "40% 40 of 40 (41.8%) 40 of 40 (42.2%) 40 of 40 (41.6%)"],
        "tests_alpha.py": ["0.01 12.1% 0 6 0 0", "0.001 2.3% 0 33 0 0", "0.0001 1.2% 0 33 0 0"],
        "importance_cut.py": ["1.0% acco,amou,card,cate,devi,hour,n_it 0 - 0 0 0.0%",
                              "2.0% acco,amou,card,cate,hour - - 0 0 0.0%", "5.0% amou,card,hour - - 0 - 0.0%"],
        "two_faults.py": ["day 261: psi_used 0.649, psi_inputs 1.034, psi_score 0.062", "coupon 1.0336 0.0032",
                          "device 0.6492 0.0191"],
        "ring_detector.py": ["busiest device [4, 11, 11] before, [11, 7, 16, 15] from the start; reference mean 6.7, "
                             "sd 2.5", "first firing: 2 days after the start",
                             "clean shops: 2.9% of days firing (0.0%, 10.0%, 0.0%, 1.7%)"],
        "audit_concept.py": ["concept fraud share 0.52% the week before, 0.75% in its second; first firing 50 days",
                             "label fraud share 0.74% the week before, 1.64% in its second; first firing never",
                             "concept fraud share 0.67% the week before, 0.97% in its second; first firing 53 days",
                             "label fraud share 0.78% the week before, 1.46% in its second; first firing 35 days",
                             "clean shops: 0.2% of days firing", "clean shops: 1.9% of days firing"],
        "minutes_to_detect.py": ["0.2 2.00 0.17 1.00 ring, harmless paged", "0.2 3.00 0.02 2.09 concept, ring",
                                 "0.1 2.00 0.21 1.00", "0.1 3.00 0.07 2.09",
                                 "0.06 false pages a week, mean delay 1.55 days (psi_used 0.2, bbse 2.75)",
                                 "the ring placed 136 orders in its 14 days; the model blocked 100% of them",
                                 "frauds passed $648 a day in the four weeks before, $1,358 in its first two",
                                 "bbse band 2.0: concept seen after 5 days, $6,988",
                                 "bbse band 3.5: concept seen after 28 days, $22,618"],
    }
    for script, frags in expect.items():
        out = run(script)
        for frag in frags:
            assert frag in out, (script, frag)
