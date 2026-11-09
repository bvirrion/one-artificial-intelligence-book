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
SOL = " ".join((ROOT / "parts/pretraining/solutions/22-data-size-and-data-quality.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True, env={**os.environ, **PINNED}).stdout


def worth(R, star):
    return (1 + star * (1 - math.exp(-R / star))) / (R + 1)


def test_exercise_arithmetic():
    R = 1_048_576 / 3_710_719
    assert round(math.exp(-R), 3) == 0.754 and round(math.exp(-1), 3) == 0.368 and round(math.exp(-4), 3) == 0.018
    assert round(1 - math.exp(-1) * 2.5, 3) == 0.080
    assert round((1 - math.exp(-1)) * 1_048_576, -2) == 662_800 and round((1 - math.exp(-R)) * 3_710_719, -2) == 913_400
    assert round(913_445 / 662_826 - 1, 2) == 0.38
    assert round(worth(3, 15.4), 3) == 0.931 and round(worth(39, 15.4), 3) == 0.379
    assert round(worth(3, 4.85), 3) == 0.809 and round(worth(39, 4.85), 3) == 0.146 and round(1 - 0.869, 2) == 0.13
    spam = (3.5217 - 3.3947) / ((3.5217 - 3.3947) + (3.8435 - 0.1787))
    rand = (3.5972 - 3.3947) / ((3.5972 - 3.3947) + (10.3583 - 6.2814))
    assert round(spam, 3) == 0.033 and round(rand, 3) == 0.047
    f = (1 - 0.469) / (1 + 0.469)
    assert round(f, 3) == 0.361 and round(1 - (1 - f) ** 0.2, 3) == 0.086
    assert round((1 - 0.8) / 1.8, 3) == 0.111 and round(1 - (1 - 1 / 9) ** 0.2, 3) == 0.023
    assert round(3.0403 - 2.9219, 3) == 0.118 and round(2.9723 - 2.9219, 3) == 0.050
    assert round(3.4874 - 3.3947, 3) == 0.093
    assert round(0.840 - 0.698, 3) == 0.142 and round(0.698 - 0.600, 3) == 0.098
    assert 131_072 - 91_511 == 39_561 and round(39_561 * 3.0 / 1e6, 3) == 0.119
    assert round(0.188 / 0.10, 2) == 1.88 and round(1 / 0.891 - 1, 2) == 0.12


PINNED_RUNS = {
    "margins.py": ["median of the reference paragraphs: 2.797", "medians: clean pieces 2.734, salad 3.063",
                   "    0.8          6.5%        1.8%", "    0.4         30.8%        8.2%",
                   "    0.0         89.9%       39.7%", "   -0.2         99.5%       72.7%"],
    "near_found.py": ["median 0.469, range 0.342 to 0.534", "threshold 0.8: 0 of 150 copies found, 0 other",
                      "threshold 0.6: 0 of 150", "threshold 0.5: 15 of 150", "threshold 0.4: 110 of 150 copies found, 0"],
    "shares.py": ["   15%    3.4769   899,276            1.009", "   30%    3.5972   715,234            0.974",
                  "   45%    3.7971   397,229            0.689", "   60%    3.9812   176,222            0.420"],
    "g1_exchange.py": ["G1      random    3.7413", "0.816", "1.013", "0.707", "0.948", "1.310", "1.105"],
    "repeat_predict.py": ["R* 4.85: 8 passes worth 2,466,610 fresh tokens; predicted 3.0403, measured 2.9723, fresh 2.9219"],
    "budget.py": ["worth per token seen: raw crawl 0.795, filtered 1.012, curated 1.000; filter keeps 0.695",
                  "raw crawl       tokens seen 1.258M  raw 1.258M  cost 1.283",
                  "filtered crawl  tokens seen 0.988M  raw 1.421M  cost 1.159", "cost 4.000",
                  "less than 0.188 per million", "worth 0.891 filtered", "pays after 23.4 runs",
                  "scarce clean    held-out 3.4810, worth 880,621 clean tokens, 0.840",
                  "scarce dirty    held-out 3.6476, worth 628,672 clean tokens, 0.600",
                  "scarce filtered held-out 3.5725, worth 731,811 clean tokens, 0.698"],
}


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(PINNED_RUNS))
def test_exercise_runs(script):
    out = run(script)
    for line in PINNED_RUNS[script]:
        assert line in out, line


def test_the_solutions_quote_the_runs():
    for phrase in ("0.754 at 0.28 passes", "0.931 at four epochs", "1.009, 0.974, 0.689 and 0.420",
                   "6.5\\,\\% of the salad is caught", "3.3\\,\\% of spam", "Jaccard similarity of only 0.469",
                   "0.816, salad at 1.013 and spam at 0.707", "predicted 3.0403", "pays after 23.4 such runs",
                   "less than 0.188 per million raw tokens"):
        assert phrase in SOL, phrase
