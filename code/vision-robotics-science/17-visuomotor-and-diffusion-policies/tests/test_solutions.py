"""The numbers the solutions quote, recomputed by their scripts (slow: every script but the
weekend one evaluates cached policies, which a fresh checkout must train first), and the
hand computations."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from lab import diffusion

HERE = Path(__file__).resolve().parents[1]
EXERCISES = HERE / "exercises"
SOL = " ".join((HERE.parents[2] / f"parts/vision-robotics-science/solutions/{HERE.name}.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


SLOW = [
    ("mode_switches.py", ("demonstrations: 0.44 switches per episode",
                          "mixture : 0.46 switches per episode (successes 0.12, failures 0.52); success 16%",
                          "diffusion: 0.92 switches per episode (successes 0.50, failures 1.45); success 56%")),
    ("timeless.py", ("with the step: loss 0.0212; samples' spread (0.07, 0.38) m/s, 0% at the clip; success 56%",
                     "without the step: loss 0.1329; samples' spread (0.15, 0.33) m/s, 0% at the clip; success 2%")),
    ("chunk_length.py", ("execute 1: success 82%, hit 14%, switches 0.58", "execute 2: success 82%, hit 16%, switches 0.50",
                         "execute 4: success 76%, hit 22%, switches 0.40", "execute 8: success 64%, hit 26%, switches 0.82")),
    ("mode_share.py", ("demonstrations going over: 0.44", "predict 1: share going up 0.54 on average, from 0.40 to 0.73 across starts",
                       "predict 8: share going up 0.24 on average, from 0.12 to 0.38 across starts")),
    ("swapped.py", ("own picture: success 76%, hit 22%", "next task's picture: success 76%, hit 20%", "empty picture: success 72%, hit 24%")),
    ("weekend.py", ("d 0.15, p 0.5: regressor offset +0.000 m, collides; denoiser collides 0.0%, goes left 50.1%",
                    "d 0.15, p 0.7: regressor offset +0.060 m, collides; denoiser collides 0.2%, goes left 70.6%",
                    "d 0.15, p 0.9: regressor offset +0.120 m, clears; denoiser collides 0.2%, goes left 86.1%",
                    "d 0.30, p 0.5: regressor offset +0.000 m, collides; denoiser collides 0.0%, goes left 50.1%",
                    "d 0.30, p 0.7: regressor offset +0.120 m, clears; denoiser collides 0.1%, goes left 70.6%",
                    "d 0.30, p 0.9: regressor offset +0.240 m, clears; denoiser collides 0.0%, goes left 86.1%")),
]


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


def test_quoted_in_the_solutions():
    for text in ("change the sign of their vertical speed 0.44 times per episode", "The mixture changes it 0.46 times per episode, 0.12 in its successes and 0.52 in its failures",
                 "0.92 times, 0.50 in its successes and 1.45 in its failures", "which switches 0.40 times",
                 "reaches a loss of 0.0212 and succeeds in 56\\,\\% of the starts", "reaches 0.1329 and succeeds in 2\\,\\%", "is $(0.15, 0.33)$\\,m/s against $(0.07, 0.38)$",
                 "executing 1 of the 8 actions succeeds in 82\\,\\% of the starts, with 0.58 sign changes per episode; 2, 82\\,\\% and 0.50; 4, 76\\,\\% and 0.40; 8, 64\\,\\% and 0.82",
                 "0.44 of the demonstrations go over. The policy of one action draws the upward route 0.54 of the time on average, from 0.40 to 0.73",
                 "the chunked one only 0.24 of the time, from 0.12 to 0.38", "succeeds in 76\\,\\% of the starts and hits in 22\\,\\%; with the next task's picture, 76\\,\\% and 20\\,\\%; with an empty scene, 72\\,\\% and 24\\,\\%",
                 "at $d = 0.15$ the regressor's offset is $+0.000$, $+0.060$ and $+0.120$\\,m for $p = 0.5, 0.7, 0.9$, and it collides, collides and clears",
                 "at $d = 0.3$, $+0.000$, $+0.120$ and $+0.240$\\,m, and it collides, clears and clears", "collides in 0.0 to 0.2\\,\\% of its 1\\,000 samples",
                 "goes left in 50.1, 70.6 and 86.1\\,\\%", "0\\,\\% success and 76\\,\\% hits, like the regressor's 84\\,\\%", "$(+0.35, -0.00)$\\,m/s",
                 "(64\\,\\% at 8 against 82\\,\\% at 1)", "gave 76 and 72\\,\\% against 76\\,\\%"):
        assert text in SOL, text


def test_hand_numbers():
    up, down = np.array([0.72, 0.68]), np.array([0.72, -0.68])
    mean = (up + down) / 2
    assert round(float(((up - mean) ** 2).sum()), 4) == 0.4624 and round(0.5 * 1.36**2, 4) == 0.9248
    assert np.allclose(np.array([0.36, 0.34]) / 0.5, up)
    xs, a = np.array([-1, -1 / 3, 1 / 3, 1]), np.array([0, 0, 4, 4])
    w = np.exp(a) / np.exp(a).sum()
    assert round(float(np.exp(4)), 2) == 54.60 and round(float(np.exp(a).sum()), 2) == 111.20 and round(float(w @ xs), 3) == 0.643
    w40 = np.exp(np.array([0, 0, 40, 0]))
    assert round(float(w40 @ xs / w40.sum()), 3) == 0.333
    s = (1 - math.exp(-0.8)) / (1 - math.exp(-0.1))
    assert round(s, 3) == 5.787 and round(100 / s, 1) == 17.3 and round(100 * math.exp(-0.7) / s, 1) == 8.6
    assert round(math.sqrt(float(diffusion.cosine_schedule(50).alpha_bar[1])), 3) == 0.999
    for p, d, clears in ((0.5, 0.15, False), (0.7, 0.15, False), (0.9, 0.15, True), (0.5, 0.3, False), (0.7, 0.3, True), (0.9, 0.3, True)):
        assert (abs(2 * p - 1) * d >= 0.1 - 1e-12) == clears
    assert round((1 + 0.1 / 0.15) / 2, 3) == 0.833 and round((1 + 0.1 / 0.3) / 2, 3) == 0.667 and 50 * 2 == 100
    for text in ("$(0.72, +0.68)$ and $(0.72, -0.68)$", "$0.68^2 = 0.4624$", "$0.5 \\times 1.36^2 = 0.9248$", "$1, 1, 54.60, 54.60$ out of $111.20$",
                 "111.20 = 0.643$", "the keypoint is $0.333$", "sum to $(1 - e^{-0.8}) / (1 - e^{-0.1}) = 5.787$", "carries $1 / 5.787 = 17.3\\,\\%$",
                 "$e^{-0.7} / 5.787 = 8.6\\,\\%$", "$\\sqrt{\\bar\\alpha_1} = 0.999$", "$(2p - 1) d$", "$4 p (1 - p) d^2$", "only when $p \\ge 0.833$",
                 "when $p \\ge 0.667$", "50 steps of 2\\,ms", "$H_a$ can be at most 2"):
        assert text in SOL, text
