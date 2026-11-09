"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from lab.runcache import PINNED

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/25-what-public-logbooks-teach.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True, env={**os.environ, **PINNED}).stdout


def test_exercise_arithmetic():
    year = 8766
    assert [round(h / year, 2) for h in (35_085, 11_904, 14_285, 43_008, 50_677)] == [4.00, 1.36, 1.63, 4.91, 5.78]
    assert [round(h / 992, 1) for h in (35_085, 11_904, 14_285, 43_008, 50_677)] == [35.4, 12.0, 14.4, 43.4, 51.1]
    assert round(112 / 38, 2) == 2.95 and round(1 - 38 / 112, 2) == 0.66
    assert round(19.9 / 28.2 * 100, 1) == 70.6 and round(105 / 113.7 * 100, 1) == 92.3 and round(1024 / 992, 3) == 1.032
    assert round(1.86 - 1.58, 2) == 0.28 and round(1.36 - 1.26, 2) == 0.10 and round(2.37 - 1.85, 2) == 0.52
    assert round(19.85 - 17.20, 2) == 2.65 and round(2.65 / 100 * 33, 2) == 0.87 and round(6.84 - 6.72, 2) == 0.12
    assert round(70 / 60 / 12 * 100, 1) == 9.7 and round(175 / 95, 2) == 1.84
    assert 305 - 252 == 53 and round(4.9888 - 4.9248, 3) == 0.064 and round(4.9888 - 4.8620, 3) == 0.127
    assert round(0.128 * 195 / 500, 3) == 0.050
    assert round(1.75 / 16.4, 2) == 0.11 and round(5.16 / 16.4, 2) == 0.31 and round(5 / 33, 2) == 0.15


def test_the_problem_arithmetic():
    plan_days = 230_000 * 12 / 86400
    assert round(plan_days, 2) == 31.94 and round(39 * 86400 / 230_000, 2) == 14.65
    over = 39 - plan_days
    assert round(over, 2) == 7.06 and round(over * 24, 1) == 169.3
    stated = 2.1 + 7.5 + 4.3 + 3.5 + 5.5 + 6
    assert round(stated, 1) == 28.9 and 7.5 + 5.5 == 13
    rate, evals, saves = 230_000 * 0.3 / 3600, 230_000 / 2000 * 4 / 60, 230_000 / 500 * 90 / 3600
    restarts, segments = 8 * 40 / 60, 8 * 250 * 12 / 3600
    assert (round(rate, 1), round(evals, 1), round(saves, 1), round(restarts, 1), round(segments, 1)) == (
        19.2, 7.7, 11.5, 5.3, 6.7)
    known = stated + rate + evals + saves + restarts + segments + 1.0
    assert round(known, 1) == 80.2 and round(over * 24 - known) == 89 and round((over * 24 - known) / 24, 1) == 3.7
    assert round(39 * 24 / 12) == 78 and round(39 * 24 / 23, 1) == 40.7
    assert round(math.sqrt(2 * 90 * 39 * 24 / 23 * 3600) / 60) == 86 and round(500 * 12.3 / 60) == 102


SEED3 = ["seed 3: first alarm 'norm spike' at update 194", "  carry on                    4.9888",
         "  halve at 600                4.9248", "  back to 100, halve          4.8620",
         "  back to 0, halve            3.6487", "  back to 100, quarter        3.8834",
         "  half the peak throughout    3.6487"]
PINNED_RUNS = {
    "poisson_week.py": ["weeks [10, 12, 23, 17, 13, 6, 7, 6], mean 11.75 events a week",
                        "P(23 or more in a week) = 0.00237; in one of 8 weeks = 0.0188",
                        "variance of the weekly counts 35.4, 3.01 times the mean"],
    "young_records.py": ["BLOOM, 1.5 GPUs a week           112.0       175         95   1.86%   1.58%",
                         "BLOOM, 1 GPU a week              168.0       175        116   1.36%   1.26%",
                         "BLOOM, 2 GPUs a week              84.0       175         82   2.37%   1.85%",
                         "OPT, notes: 2 machines a day      12.0        83         38  19.85%  17.20%",
                         "OPT, table: 38 in 56 days         35.4        83         65   6.84%   6.72%"],
    "opt_sheet.py": ["notes, a failure every 12 h: failures 6.2 days, sheet 39.6 days, 16.4 on no line",
                     "table, 38 in 56 days: failures 1.9 days, sheet 35.3 days, 20.7 on no line",
                     "hangs in the table 7 of 38 failures; at the notes' rate 20.6",
                     "         1 h               0.29                0.86", "         3 h               0.88                2.58",
                     "         6 h               1.75                5.16", "        12 h               3.50               10.32"],
    "watch_sweep.py": ["failing, peak 0.128: largest norm over its median 45.3 at 937, largest loss deviation 3.8 at 269",
                       "healthy, peak 0.008: largest norm over its median 1.4 at 146, largest loss deviation 2.8 at 468",
                       "first rises 0.1 above its lowest at update 305",
                       "      2        4  norm spike at 252                     none               0",
                       "      6       12  norm spike at 252                     none               0",
                       "     10        4  norm spike at 666                     none               0"],
    "reshuffle.py": ["the same order  first alarm 'norm spike' at 252, held-out 4.9936",
                     "order 11        first alarm 'norm spike' at 275, held-out 5.0510",
                     "order 12        first alarm 'norm spike' at 247, held-out 4.9356",
                     "order 13        first alarm 'norm spike' at 277, held-out 5.0352"],
    "analogue_seed3.py": SEED3,
}


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(PINNED_RUNS))
def test_exercise_runs(script):
    out = run(script)
    for line in PINNED_RUNS[script]:
        assert line in out, line


def test_the_solutions_quote_the_runs():
    for phrase in ("a GPU's mean time between failures of 4.00 years for the table, 1.36 for the notes",
                   "the table missed 66\\,\\% of OPT's failures", "$19.9 / 28.2 = 70.6\\,\\%$",
                   "$105 / 113.7 = 92.3\\,\\%$", "a chance of 0.00237", "a chance of 0.0188",
                   "The variance of the weekly counts is 35.4, 3.01 times the mean",
                   "1.86\\,\\% at the team's interval and 1.58\\,\\% at Young's", "the share is 19.85\\,\\% against 17.20\\,\\%",
                   "the watch fires at updates 275, 247 and 277", "the runs end at 5.0510, 4.9356 and 5.0352",
                   "raises its first alarm at update 252", "a factor of 10 not until update 666",
                   "The largest jump of the failing run's norm over its median is 45.3, at update 937",
                   "its largest deviation is 3.8, at update 269", "first rises 0.1 above its lowest at update 305",
                   "The healthy run's largest norm jump is 1.4 and its largest loss deviation 2.8",
                   "it is 1.9 days and 20.7 are on no line", "which become 20.6 at the notes' rate",
                   "cost 0.29, 0.88, 1.75 and 3.50 days, and the scaled ones 0.86, 2.58, 5.16 and 10.32",
                   "That is 80.2 hours", "its first alarm falls at update 194",
                   "ends at 4.9888, the late halving at 4.9248"):
        assert phrase in SOL, phrase
