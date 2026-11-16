"""The numbers the solutions quote, recomputed by their scripts (each runs many loops or reads
the corpus, so they are marked `reference`), and the hand computations."""
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

HERE = Path(__file__).resolve().parents[1]
EXERCISES = HERE / "exercises"
TEXT = (HERE.parents[2] / f"parts/vision-robotics-science/solutions/{HERE.name}.tex").read_text(
    encoding="utf8")
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", " ".join(TEXT.split()))


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, script], capture_output=True, text=True,
                         cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


SLOW = [
    ("start.py", ("start 2: median 10 (quartiles 5 to 16), mean 12.3",
                  "start 10: median 15 (quartiles 11 to 20), mean 18.5",
                  "start 40: median 42 (quartiles 30 to 47), mean 37.1")),
    ("radius.py", ("radius 0.0: hits in 50 hours 7.58, close pairs in round 1 0.8",
                   "radius 0.5: hits in 50 hours 7.60, close pairs in round 1 0.1",
                   "radius 1.0: hits in 50 hours 7.55", "radius 2.0: hits in 50 hours 7.23",
                   "radius 3.0: hits in 50 hours 5.53")),
    ("replicates.py", ("top 1, 0 more each: loop 60 hours, the pick is a hit 64%",
                       "top 3, 1 more each: loop 57 hours, the pick is a hit 71%",
                       "top 3, 3 more each: loop 51 hours, the pick is a hit 70%",
                       "top 5, 3 more each: loop 45 hours, the pick is a hit 71%",
                       "top 3, 6 more each: loop 42 hours, the pick is a hit 66%",
                       "top 10, 3 more each: loop 30 hours, the pick is a hit 65%")),
    ("blind.py", ("blind surrogate: median 49 (quartiles 30 to 97), mean 73.7",)),
    ("rewrite.py", ("What is a prime number? -> quant/27-getting-access-fx, quant/01-no-arbitrage",
                    "-> math/02-addition-and-subtraction, biology/05-evidence-of-evolution, "
                    "math/02-arithmetic-gcd",
                    "-> physics/04-mirrors-reflection, physics/08-light-straight-lines, "
                    "earth/25-remote-sensing-gis")),
    ("overlap.py", ("runs of 6 words: 14 of 300 held-out sentences share one",
                    "runs of 10 words: 1 of 300 held-out sentences share one")),
    ("speedup.py", ("random search: 0.62 hits in 60 hours",
                    "noise 0.05: loop 9.47 hits, speed-up 15.3 (11.9 to 21.0)",
                    "noise 0.30: loop 6.78 hits, speed-up 10.9 (8.4 to 15.1)",
                    "noise 1.00: loop 2.74 hits, speed-up 4.4 (3.3 to 6.2)",
                    "noise 2.00: loop 1.80 hits, speed-up 2.9 (2.1 to 4.1)",
                    "noise 4.00: loop 1.34 hits, speed-up 2.2 (1.6 to 3.1)",
                    "noise 8.00: loop 1.33 hits, speed-up 2.1 (1.6 to 3.0)")),
]


def ei(mu, sd, best):
    z = (mu - best) / sd
    return (mu - best) * norm.cdf(z) + sd * norm.pdf(z)


def test_hand_computations():
    assert round(1001 / 11, 1) == 91.0 and round(62 / 11, 1) == 5.6
    p, h = 1.0, 0
    while p > 0.5:
        p *= (990 - h) / (1000 - h)
        h += 1
    assert (h, round(p, 3)) == (67, 0.498)
    none = np.prod([(990 - j) / (1000 - j) for j in range(60)])
    assert round(none, 3) == 0.537 and 60 * 10 / 1000 == 0.6
    var = 990 * 1001 * 10 / (11 ** 2 * 12)
    assert 80 < var ** 0.5 < 85
    assert round(0.353 * (2 / np.pi) ** 0.5, 3) == 0.282
    assert round(-0.2 * 0.0228 + 0.1 * 0.0540, 5) == 0.00084
    assert round(-0.8 * 0.0912 + 0.6 * 0.1640, 4) == 0.0254
    assert round(ei(1.2, 0.6, 2.0) / ei(1.8, 0.1, 2.0)) == 30 and round(norm.cdf(-4 / 3), 3) == 0.091
    assert [round(ei(m, s, 1.95), 4) for m, s in ((1.9, 0.05), (1.5, 0.3), (1.0, 0.8))] == \
        [0.0042, 0.0088, 0.046]
    assert round((0.7 * 0.3 / 100) ** 0.5, 3) == 0.046
    for text in ("$1\\,001/11 = 91.0$", "$62/11 = 5.6$", "$0.353 \\times 0.798 = 0.282$",
                 "= 0.537$", "$\\mathrm{EI} = -0.95 \\times 0.1175 + 0.8 \\times 0.1971 = 0.0460$"):
        assert text in SOL, text


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text
