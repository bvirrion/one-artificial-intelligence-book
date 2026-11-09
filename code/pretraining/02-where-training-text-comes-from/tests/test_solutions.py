"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import math
import re
import subprocess
import sys
from pathlib import Path
from urllib.robotparser import RobotFileParser

import pytest
from lab.crawl import allowed

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/02-where-training-text-comes-from.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off
LOSS = {"web": (1.00, 0.95, 1.60, 1.10), "encyclopaedia": (1.20, 0.80, 2.00, 1.40), "books": (1.05, 1.10, 2.20, 1.30),
        "news": (1.02, 1.00, 2.10, 1.25), "code": (1.80, 1.70, 0.70, 1.90), "forum": (1.15, 1.10, 1.50, 0.90)}


def score(tokens):
    """The problem's crude rule: per domain, the smallest loss in the mix, +0.05 for a source under 5 %."""
    total = sum(tokens.values())
    cols = [min(LOSS[s][d] + (0.05 if n / total < 0.05 else 0) for s, n in tokens.items()) for d in range(4)]
    return [round(c, 2) for c in cols], round(sum(cols) / 4, 4)


def test_exercises():
    assert round(100 * 3872 / 4279, 1) == 90.5 and round(100 * 3132 / 3872, 1) == 80.9
    assert round(15291460 / 7573875, 2) == 2.02 and round(100 * (7573875 / 4162607 - 1)) == 82
    assert round(1.669 / math.log(2), 2) == 2.41 and round(1.683 / math.log(2), 2) == 2.43
    assert 7573875 - 275 == 7573600
    own = {"math": 2.56, "physics": 2.86, "biology": 3.08, "chemistry": 2.92, "earth": 2.90, "quant": 2.83}
    pooled = {"math": 3.02, "physics": 3.17, "biology": 3.59, "chemistry": 3.28, "earth": 3.23, "quant": 3.29}
    other = {"math": 3.44, "physics": 3.43, "biology": 3.92, "chemistry": 3.62, "earth": 3.47, "quant": 3.81}
    worse = {k: round(pooled[k] - own[k], 2) for k in own}
    better = {k: round(other[k] - pooled[k], 2) for k in own}
    assert min(worse.values()) == worse["physics"] == 0.31 and max(worse.values()) == worse["biology"] == 0.51
    assert min(better.values()) == better["earth"] == 0.24 and max(better.values()) == better["quant"] == 0.52
    assert 1 + 365 + 45 + 19 + 10 == 440


def test_robots_exercise():
    robots = "User-agent: *\nDisallow: /archive/\nAllow: /archive/*.html$\nDisallow: /*.json\n"
    reader = RobotFileParser()
    reader.parse(robots.splitlines())
    paths = ["/archive/2024/note.html", "/archive/2024/note.html?x=1", "/data/list.json", "/archive/"]
    assert [allowed(robots, "bot", "https://a.example" + p) for p in paths] == [True, False, False, False]
    assert [reader.can_fetch("bot", "https://a.example" + p) for p in paths] == [False, False, True, False]


def test_problem():
    admitted = {"web": 0.3 * 120, "encyclopaedia": 4, "books": 6, "news": 20, "code": 0.85 * 30}
    assert sum(admitted.values()) == 91.5
    cost = {"web": 2, "encyclopaedia": 1, "books": 3, "news": 25, "code": 4}
    assert sum(admitted[s] * cost[s] for s in admitted) == 696
    assert score(admitted) == ([1.00, 0.85, 0.70, 1.10], 0.9125)
    assert round(100 * 4 / 91.5, 1) == 4.4
    bought = dict(admitted, forum=15)
    assert sum(bought.values()) == 106.5 and 15 * 20 + 15 == 315 and score(bought) == ([1.00, 0.85, 0.70, 0.90], 0.8625)
    gaps = {s: round(max(min(LOSS[o][d] for o in LOSS if o != s) - LOSS[s][d] for d in range(4)), 2) for s in LOSS}
    assert gaps == {"web": 0.02, "encyclopaedia": 0.15, "books": -0.05, "news": -0.02, "code": 0.80, "forum": 0.20}
    assert round(100 * 12 / 99.5, 1) == 12.1 and round(100 * 315 / 696) == 45
    more = dict(admitted, web=admitted["web"] + 12)
    assert sum(more.values()) == 103.5 and round(100 * 4 / 103.5, 1) == 3.9 and score(more)[1] == 0.9125


def test_numbers_are_in_the_solutions():
    for s in ("7\\,573\\,600", "4\\,162\\,607", "1.42", "0.9125", "0.8625", "696", "103.5", "440 in all", "139"):
        assert s in SOL, s


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True).stdout


@pytest.mark.reference
def test_exercise_runs():
    out = run("zlib_members.py")
    assert "275 of 7,573,875" in out and "4279 members" in out and "4,162,607 bytes" in out
    out = run("language_guess.py")
    assert "es           45            0                        6          1.42" in out
    assert "ar           45            0                       27" in out
    out = run("pooled.py")
    assert "math       own 2.56  pooled 3.02  best other 3.44" in out and "quant      own 2.83  pooled 3.29" in out
    out = run("spdx_policy.py")
    assert "scikit-learn   365 tagged files,  365 admitted" in out and "'MIT AND GPL-3.0-only': False" in out
    out = run("copies.py")
    assert "180 exact copies" in out and "robots: copy yes, original no         32" in out
