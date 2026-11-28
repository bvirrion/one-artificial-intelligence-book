"""The numbers the solutions and the weekend problem quote, recomputed by the exercise scripts. hierarchical.py and
bandwidth.py are measured on this laptop: their timings are checked against the solutions' rounded words (marked
reference, skipped in CI), and what the solutions argue from them is checked on any machine."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]


def plain(path):
    return " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", (ROOT / path).read_text(encoding="utf8")).split())


SOL = plain("parts/distributed/solutions/25-many-clusters-many-teams.tex")
OUTPUTS = {}


def script(name):
    if name not in OUTPUTS:
        OUTPUTS[name] = subprocess.run([sys.executable, name], cwd=HERE / "exercises", capture_output=True, text=True,
                                       check=True, env={**os.environ, "OMP_NUM_THREADS": "1"}, timeout=1800).stdout
    return OUTPUTS[name]


CASES = [
    ("link_speed.py", "  1 Gb/s, follow free slots: late  67.1 h", "late on average against 2.5"),
    ("link_speed.py", "  1 Gb/s, follow the data  : late   2.5 h, egress $    592", "its bill grows from \\$592"),
    ("link_speed.py", " 10 Gb/s, follow free slots: late   5.8 h", "at 10 Gb/s, 5.8 against 1.4"),
    ("link_speed.py", "100 Gb/s, follow free slots: late   1.0 h, egress $ 63,506", "it still bills \\$63\\,506"),
    ("link_speed.py", "100 Gb/s, follow the data  : late   0.9 h, egress $ 20,905", "at 100 Gb/s, 1.0 against 0.9"),
    ("factor.py", "factor 0.25: late  1.4 h, egress $  3,926,  88.0 jobs moved", "1.4 hours late, \\$3\\,926, 88 jobs moved"),
    ("factor.py", "factor 0.05: late  1.7 h, egress $  1,188,  52.8 jobs moved", "moves only 52.8 jobs"),
    ("factor.py", "factor 1.00: late  1.5 h, egress $ 12,695, 143.8 jobs moved", "it moves 143.8 jobs and is 1.5 hours late"),
    ("factor.py", "factor 4.00: late  2.3 h, egress $ 27,744, 210.2 jobs moved", "moves 210.2 jobs and is 2.3 hours late for \\$27\\,744"),
    ("quota_split.py", "k = 1.5   a 16, b 24, c 24: mean wait a   6.4 h, b   7.7 h, c   2.6 h; 25% idle",
     "mean waits 6.4, 7.7 and 2.6 hours, 25 per cent idle"),
    ("quota_split.py", "k = 2     a 17, b 23, c 24: mean wait a   3.1 h, b  10.0 h, c   2.6 h; 24% idle",
     "17 slots: 3.1, 10.0 and 2.6, 24 per cent idle"),
    ("quota_split.py", "k = 3     a 26, b 19, c 19: mean wait a   0.6 h, b  18.0 h, c   9.8 h; 33% idle",
     "26 slots: 0.6, 18.0 and 9.8, 33 per cent idle"),
    ("quota_split.py", "original  a 32, b 16, c 16: mean wait a   0.2 h, b  32.1 h, c  20.1 h; 41% idle",
     "0.2, 32.1 and 20.1 with 41 per cent idle"),
    ("saves.py", "saves every 0.5 h: 125 stops,   105 slot-hours lost (0.6% of those held)", "125 stops, 105 slot-hours lost, 0.6 per"),
    ("saves.py", "saves every 2.0 h: 141 stops,   285 slot-hours lost (1.6% of those held)", "141 stops, 285 lost, 1.6 per"),
    ("saves.py", "saves never      : 156 stops,   587 slot-hours lost (3.2% of those held), mean wait a  0.1 h, b  1.2 h",
     "156 stops, 587 lost, 3.2 per cent"),
    ("threshold.py", "short, claim above 0.06 :", "claims 150.5 improvements and confirms 3.0"),
    ("threshold.py", "150.5 claimed,  3.0 confirmed", "claims 150.5 improvements and confirms 3.0"),
    ("threshold.py", "short, two seeds each   : 40.0 runs a week, 102.6 claimed,  3.3 confirmed", "with two seeds per idea, 102.6 and 3.3"),
    ("threshold.py", "long, three seeds       :  9.9 runs a week,  10.6 claimed,  5.2 confirmed", "claims 10.6 and confirms 5.2"),
    ("home_first.py", "stay                       : east's jobs late  7.78 h, west's  0.30 h", "7.78 hours late staying home and west's 0.30"),
    ("home_first.py", "follow the data            : east's jobs late  2.08 h, west's  0.77 h", "cuts east's to 2.08 and raises west's to 0.77"),
    ("home_first.py", "follow the data, home first: east's jobs late  1.96 h, west's  0.81 h", "1.96 and 0.81"),
    ("home_first.py", "home first, 16 slots lent  : east's jobs late  3.95 h, west's  0.40 h", "west's jobs are 0.40 hours late, at the price of east's at 3.95"),
    ("weekend.py", "    2 TB: copy  0.019 days, bill  0.04 days, W* =   0.06 days", "2 TB copies in 0.019 days with a bill worth 0.04"),
    ("weekend.py", "   20 TB: copy  0.185 days, bill  0.40 days, W* =   0.59 days", "20 TB, 0.185 and 0.40, $W^\\ast = 0.59$"),
    ("weekend.py", "  400 TB: copy  3.704 days, bill  8.00 days, W* =  11.70 days", "400 TB, 3.704 and 8.00, $W^\\ast = 11.70$ days"),
    ("weekend.py", "   10 Gb/s: k = 1: 11.70, k = 4:  5.70, k = 16:  4.20, k = 1000:  3.71 days; floor 3.70",
     "11.70, 5.70, 4.20 and 3.71 days, never below the floor $D/R = 3.70$"),
    ("weekend.py", "  100 Gb/s: k = 1:  8.37, k = 4:  2.37, k = 16:  0.87, k = 1000:  0.38 days; floor 0.37",
     "8.37, 2.37, 0.87 and 0.38, floor 0.37"),
    ("weekend.py", "  W =  5: v >= $ 6,171 a day", "\\$6\\,171"),
    ("weekend.py", "  W =  8: v >= $ 1,862 a day", "\\$1\\,862"),
    ("weekend.py", "  W = 11: v >= $ 1,096 a day", "\\$1\\,096"),
    ("weekend.py", "  W = 14: v >= $   777 a day", "\\$777"),
]


@pytest.mark.parametrize("name,printed,phrase", CASES)
def test_case(name, printed, phrase):
    assert phrase in SOL, phrase
    assert printed in script(name), printed


def ms(text, label):
    return float(re.search(re.escape(label) + r"\s*:\s+([\d.]+) ms", text).group(1))


def bandwidth_rows():
    return [float(x) for x in re.findall(r": +([\d.]+) ms per step", script("bandwidth.py"))]


def test_measured_exercises_hold_on_any_machine():
    """What the solutions argue from the timings, without the laptop's digits: a CI runner's four processes on few
    cores wait longer than this laptop's (49.9 ms against about 37 for one row on GitHub's ubuntu-24.04)."""
    h = script("hierarchical.py")
    assert len(set(re.findall(r"validation loss ([\d.]+)", h))) == 1  # the same loss three times
    assert ms(h, "35 ms, two levels") < ms(h, "35 ms, ring")
    rows = bandwidth_rows()
    assert len(rows) == 8
    assert rows[3] > max(rows[1], rows[2]) > rows[0]  # every step: both costs add
    for one, eight in ((rows[1], rows[5]), (rows[2], rows[6]), (rows[3], rows[7])):
        assert eight < one / 2  # averaging every 8 steps pays each cost far less often


@pytest.mark.reference
def test_measured_exercises_match_the_words():
    h = script("hierarchical.py")
    base, ring, tree = ms(h, "no delay, ring"), ms(h, "35 ms, ring"), ms(h, "35 ms, two levels")
    assert "about 45 ms" in SOL and "about 220 ms for the ring" in SOL
    assert abs(tree - (base + 35)) < 12 and 190 < ring < 250
    rows = bandwidth_rows()
    assert "the delay alone costs about 220 ms a step and the bandwidth alone about 235" in SOL
    assert 190 < rows[1] < 250 and 205 < rows[2] < 265 and 400 < rows[3] < 490
    assert "about 34 ms with the delay, 37 with the bandwidth, 62 with both" in SOL
    assert 25 < rows[5] < 45 and 28 < rows[6] < 48 and 50 < rows[7] < 75


def test_part_two_arithmetic():
    assert "Reuse divides the bill, not the copy time" in SOL
    assert "just below the break-even of 11.7 at \\$1\\,000 a day" in SOL
