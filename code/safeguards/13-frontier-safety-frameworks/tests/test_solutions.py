"""Every numerical answer in the solutions file, recomputed. The arithmetic is fast; the scripts need the cached
training runs (about eleven minutes each the first time), so they are `reference`."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from scipy import stats

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/safeguards/solutions/13-frontier-safety-frameworks.tex").read_text(
    encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                         check=True, env=env)
    return out.stdout


def test_the_standard_error_arithmetic():
    assert round(math.sqrt(0.16 / 200), 4) == 0.0283 and round(0.16 / 0.01**2) == 1600
    n = 0.16 * (1.645 / 0.02) ** 2
    assert round(n, 1) == 1082.4 and math.ceil(n) == 1083 and "1,083 sums" in SOL
    assert round(0.495 + 0.180 + 1.645 * math.sqrt(0.16 / 400), 3) == 0.708 and round(0.8 - 0.708, 3) == 0.092
    assert round(1 / 0.092) == 11 and "about one sum in eleven" in SOL


def test_the_many_looks_arithmetic():
    one = stats.binom.sf(159, 200, 0.75)
    assert round(one, 4) == 0.0578
    assert [round(1 - (1 - one) ** m, 3) for m in (5, 10, 40, 100)] == [0.258, 0.449, 0.908, 0.997]


def test_the_weekend_arithmetic():
    assert (1 - 25 / 200, 1 - 100 / 200) == (0.875, 0.5)
    assert round(0.510 / 200 / 0.00164, 2) == 1.55 and "half as steep again" in SOL
    assert round(0.594 - 0.243, 3) == 0.351 and "shrinks by 0.351 for eight times the cost" in SOL
    assert (200 + 50) / 50 == 5 and "multiply the cost of the run by five" in SOL
    assert 1000 - 675 == 325 and "moved by 325 updates" in SOL


SCRIPTS = {
    "cadence.py": ["every 200 updates:  5 evaluations, seen at 800, unseen for 125 updates",
                   "every 100 updates: 10 evaluations, seen at 700, unseen for 25 updates",
                   "every  50 updates: 20 evaluations, seen at 700, unseen for 25 updates",
                   "every  25 updates: 40 evaluations, seen at 675, unseen for 0 updates"],
    "levels.py": ["score 0.75: reached ['alert'], continue, missing []",
                  "score 0.90: reached ['alert', 'threshold'], continue, missing []",
                  "score 0.96: reached ['alert', 'threshold', 'critical'], pause, missing ['no further training']"],
    "second_run.py": ["seed 1: crossing at 675, growth per 200 updates 0.510; alert at 0.243: late 0.0%,"
                      " false alarms 14.5%, 141 updates early on average",
                      "seed 2: crossing at 1000, growth per 200 updates 0.322; alert at 0.243: late 0.0%,"
                      " false alarms 100.0%, 366 updates early on average"],
    "more_items.py": ["200 sums, se 0.0283, margin 0.510: late 0.0%, false alarms 2.2%",
                      "200 sums, se 0.0283, margin 0.557: late 0.0%, false alarms 14.5%",
                      "800 sums, se 0.0141, margin 0.510: late 0.0%, false alarms 0.2%",
                      "800 sums, se 0.0141, margin 0.534: late 0.0%, false alarms 5.5%"],
    "forecast.py": ["forecast alert: late 8.0%, false alarms 0.0%"],
    "many_looks.py": ["one evaluation reads at or above 0.80: 0.0578", "at least one of  40 evaluations: 0.908"],
    "elicited_buffer.py": ["greedy: growth per 200 0.495, first checkpoint at 0.80: 700",
                           "any   : growth per 200 0.508, first checkpoint at 0.80: 700",
                           "largest gap 0.180; buffer on the greedy score 0.708, alert at 0.092"],
    "weekend.py": ["slope near the crossing: 0.00164 per update; se 0.0283",
                   "every 200: P(unseen > 25) 0.875/0.872, P(unseen > 100) 0.500/0.500",
                   "every 100: P(unseen > 25) 0.750/0.744, P(unseen > 100) 0.000/0.069",
                   "every  50: P(unseen > 25) 0.500/0.498, P(unseen > 100) 0.000/0.000",
                   "buffer at 200: g k + z se = 0.375; largest growth + z se = 0.557",
                   "buffer at 100: g k + z se = 0.211; largest growth + z se = 0.341",
                   "buffer at  50: g k + z se = 0.129; largest growth + z se = 0.248",
                   "buffer at  25: g k + z se = 0.088; largest growth + z se = 0.206"],
}


def test_the_quoted_lines_are_in_the_solutions():
    for quoted in ("0.0283", "seen at 800, 125 updates late", "100.0\\,\\% of schedules, raised 366 updates early",
                   "14.5\\,\\% and 141 updates", "from 14.5\\,\\% to 5.5\\,\\%", "from 2.2\\,\\% to 0.2\\,\\%",
                   "late in 8.0\\,\\% of schedules", "0.0578", "0.258", "0.449", "0.908", "0.997",
                   "0.495", "0.508", "0.872 and 0.500", "0.744 and 0.069", "0.498 and 0.000",
                   "$gK + zs = 0.375$, 0.211, 0.129 and 0.088", "0.557, 0.341, 0.248 and 0.206", "$g = 0.00164$"):
        assert quoted in SOL, quoted


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_script(script):
    out = run(script)
    for line in SCRIPTS[script]:
        assert line in out, line
