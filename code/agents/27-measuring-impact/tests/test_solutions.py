"""Every number in chapter 27's solutions: each exercise script runs, and its output holds the
numbers the solution quotes. All are seeded simulations of a few seconds; ex2 takes about 11 s
and is `reference`, the rest are fast."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / f"parts/agents/solutions/{HERE.name}.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)

CASES = {
    "ex1_windows.py": (
        [" 2 weeks each side: this year -0.167, last -0.180",
         " 4 weeks each side: this year -0.229, last -0.249",
         " 8 weeks each side: this year -0.235, last -0.258"],
        ["$-0.167$ this year and $-0.180$ last year; with 4, $-0.229$ and $-0.249$; with 8, "
         "$-0.235$ and $-0.258$"]),
    "ex2_seasons.py": (
        ["seasons (0.4, 0.4): this year against last -0.073 (sd 0.019",
         "seasons (0.55, 0.4): this year against last -0.006",
         "seasons (0.4, 0.55): this year against last -0.132"],
        ["finds $-0.073$ on average, against $-0.072$", "$-0.006$; with the second larger, "
         "$-0.132$", "about 0.019"]),
    "ex3_peeking.py": (
        ["by weekly looks in 0.230, by one look at 26 weeks in 0.030"],
        ["find one in 0.230 of the desks; a single look at 26 weeks in 0.030"]),
    "ex4_share.py": (
        ["held out 0.02: half-width 0.135, power 0.21,   1.7",
         "held out 0.05: half-width 0.081, power 0.49,   5.1",
         "held out 0.10: half-width 0.058, power 0.78,  10.4",
         "held out 0.20: half-width 0.043, power 0.95,  19.8",
         "held out 0.50: half-width 0.034, power 1.00,  51.0"],
        ["$\\pm 0.135$ and power 0.21", "$\\pm 0.081$ and 0.49", "$\\pm 0.058$ and 0.78",
         "$\\pm 0.043$ and 0.95", "$\\pm 0.034$ and 1.00", "1.7, 5.1, 10.4, 19.8 and 51.0"]),
    "ex5_bar.py": (
        ["bar +1.2: deflection 0.192, resolved 0.998, minutes 9.73",
         "bar +0.8: deflection 0.381, resolved 0.990, minutes 7.68",
         "bar +0.5: deflection 0.528, resolved 0.972, minutes 6.46",
         "bar +0.2: deflection 0.673, resolved 0.938, minutes 5.63",
         "bar -0.4: deflection 0.901, resolved 0.858, minutes 5.05, unresolved 0.142"],
        ["from 0.192 to 0.901", "from 9.73 to 5.05", "from 0.998 to 0.858",
         "saves 1.22 minutes a question for 0.018 more unresolved"]),
    "ex6_chosen.py": (
        ["assigned at random: saved 3.22 [2.89, 3.55]",
         "chosen by agents  : saved 10.27 [9.99, 10.54], 0.573 drafted",
         "true saving on the drafted tickets: 2.09"],
        ["3.22 minutes a ticket, with an interval of 2.89 to 3.55", "draft 0.573",
         "10.27 minutes saved, from 9.99 to 10.54", "really saved 2.09 minutes"]),
    "ex7_novelty.py": (
        [" 4 weeks: estimate -0.170", "true average over them -0.160",
         " 8 weeks: estimate -0.121", "true average over them -0.110",
         "26 weeks: estimate -0.083", "true average over them -0.075",
         "43 weeks: estimate -0.076", "true average over them -0.069"],
        ["$-0.170$ after 4 weeks, $-0.121$ after 8, $-0.083$ after 26 and $-0.076$ after 43",
         "$-0.160$, $-0.110$, $-0.075$ and $-0.069$"]),
    "ex8_clusters.py": (
        ["customer-weeks: n  132158, difference -0.0260 [-0.0354, -0.0165], half-width 0.0095",
         "customers     : n    5083, difference -0.0260 [-0.0411, -0.0108], half-width 0.0152",
         "customer-weeks: the interval covers the true effect in 0.830",
         "customers     : the interval covers the true effect in 0.960"],
        ["132\\,158 observations and a half-width of 0.0095", "5\\,083 and 0.0152",
         "$-0.0260$", "in 0.830 of them, the second in 0.960"]),
    "pb_money.py": (
        [" 4 weeks: 172 tickets avoided a week, 1.00 min saved a ticket; net 8136 a month "
         "[ 2299, 13972]", "net 7844 a month [ 3723, 11966]", "net 8528 a month [ 5034, 12022]",
         "net 6450 a month [ 3494,  9406]", "net 6775 a month [ 4011,  9540]",
         " 4 weeks, 100 draws: mean net 6289 a month, mean se 2764",
         "13 weeks, 100 draws: mean net 5875 a month, mean se 1763; lower end above zero in 0.93",
         "17 weeks, 100 draws: mean net 5838 a month, mean se 1630; lower end above zero in 1.00",
         "26 weeks, 100 draws: mean net 5647 a month, mean se 1467",
         "43 weeks, 100 draws: mean net 5511 a month, mean se 1335"],
        ["8\\,136 a month [2\\,299, 13\\,972]", "7\\,844 [3\\,723, 11\\,966]",
         "8\\,528 [5\\,034, 12\\,022]", "6\\,450 [3\\,494, 9\\,406]", "6\\,775 [4\\,011, 9\\,540]",
         "Mean net 6\\,289, 5\\,966, 5\\,875, 5\\,838, 5\\,639, 5\\,647 and 5\\,511",
         "from 2\\,764 down to 1\\,335", "0.93 of the draws at 13 weeks, 1.00 at 17",
         "$5\\,838 / 1\\,630 = 3.6$"]),
}
SLOW = {"ex2_seasons.py"}


@pytest.mark.parametrize("script", [pytest.param(s, marks=pytest.mark.reference if s in SLOW
                                                 else ()) for s in sorted(CASES)])
def test_solution(script):
    out = subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True,
                         text=True, cwd=EXERCISES, check=True, timeout=600).stdout
    lines, phrases = CASES[script]
    for line in lines:
        assert line in out, line
    for p in phrases:
        assert p in SOL, p


def test_derived():
    assert round(5838 / 1630, 1) == 3.6 and round(1.96 + 1.645, 1) == 3.6
    assert round(1.22 / 0.018) == 68 and round((6.46 - 5.63) / (0.062 - 0.028)) == 24
    assert round(5647 - 3000, -2) == 2600 and (5647 - 3000) / 1467 < 1.96
