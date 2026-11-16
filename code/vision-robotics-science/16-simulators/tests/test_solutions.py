"""The numbers the solutions quote, recomputed by their scripts."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
EXERCISES = HERE / "exercises"
SOL = " ".join((HERE.parents[2] / f"parts/vision-robotics-science/solutions/{HERE.name}.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)
TEX = " ".join((HERE.parents[2] / f"parts/vision-robotics-science/{HERE.name}.tex").read_text(encoding="utf8").split())


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


FAST = [
    ("eps_step.py", ("eps 0.001 (stable below 0.68 ms): 16.9* 16.8* 16.8* 16.9* 14.8*",
                     "eps 0.010 (stable below 6.80 ms): 16.9 16.7 16.5* 16.3* 14.8*",
                     "eps 0.100 (stable below 67.96 ms): 17.2 17.0 16.7 16.2 15.1")),
    ("restitution.py", ("restitution 0.5 at c = 48.1 N s/m, damping ratio 0.241; the linear formula wants 0.215 (c = 43.1)",)),
    ("pgs_stack.py", ("1 sweeps: worst approach 4.9050 mm/s; impulses / (m g dt) 1.000, 0.500, 0.250",
                      "3 sweeps: worst approach 2.7591 mm/s; impulses / (m g dt) 1.875, 1.156, 0.578",
                      "10 sweeps: worst approach 0.3683 mm/s; impulses / (m g dt) 2.850, 1.887, 0.944",
                      "30 sweeps: worst approach 0.0012 mm/s; impulses / (m g dt) 3.000, 2.000, 1.000")),
    ("damped_limit.py", ("c = 0.0 N s/m: stable up to 20.00 ms", "c = 20.0 N s/m: stable up to 18.09 ms (h^2 k + 2 h c < 4 m gives 18.10 ms)",
                         "c = 100.0 N s/m: stable up to 12.36 ms")),
    ("robust_pid.py", ("s11's gains (160, 50, 16): 8% of worlds held, settles in 0.79 s in the simulator",
                       "gains (80, 200, 8): 100% of worlds held, settles in 2.26 s in the simulator",
                       "gains (320, 200, 32): 100% of worlds held, settles in 2.37 s in the simulator",
                       "gains (80, 50, 16): 100% of worlds held, settles in 3.17 s in the simulator")),
]


@pytest.mark.parametrize(("script", "expected"), FAST)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


def test_weekend():
    out = run("weekend.py")
    for text in ("1. c = 0.0: stable up to 2.828 ms", "1. c = 20.0: stable up to 2.635 ms", "2. settled depth 0.2196 mm",
                 "3. step 1.0 ms: at 2.0 m/s, 0% pass through; bound 5.00 m/s", "3. step 2.5 ms: at 2.0 m/s, 0% pass through; bound 2.00 m/s",
                 "3. step 2.6 ms: at 2.0 m/s, 4% pass through; bound 1.92 m/s"):
        assert text in out, text
    costs = [float(c) for c in re.findall(r"4\. physics step [\d.]+ ms: ([\d.]+) s per simulated second", out)]
    assert len(costs) == 2 and 2.5 < costs[1] / costs[0] < 5.5            # timed: shape, not digits


def test_quoted_in_the_solutions():
    for text in ("the printed 4.5\\,cm", "16.9, 16.8, 16.8, 16.9 and 14.8\\,cm", "the distances are 16.9, 16.7, 16.5, 16.3 and 14.8\\,cm",
                 "the block slides 17.2\\,cm at 1\\,ms", "0.68, 6.80 and 67.96\\,ms", "needs $c = 48.1$\\,N\\,s/m, a damping ratio of 0.241",
                 "$\\zeta = \\ln 2 / \\sqrt{\\pi^2 + \\ln^2 2} = 0.215$, $c = 43.1$", "the worst approach is 4.9050\\,mm/s and the impulses are 1.000, 0.500 and 0.250",
                 "after 3, 2.7591\\,mm/s; after 10, 0.3683\\,mm/s with 2.850, 1.887 and 0.944; after 30, 0.0012\\,mm/s with 3.000, 2.000 and 1.000",
                 "finds 20.00\\,ms without the damper, 18.09\\,ms with 20\\,N\\,s/m", "and 12.36\\,ms with 100",
                 "hold the block in 8\\,\\% of the twelve worlds (one)", "$(80, 200, 8)$, hold it in all twelve, as do $(320, 200, 32)$ and $(80, 50, 16)$",
                 "they settle in 2.26, 2.37 and 3.17\\,s, against 0.79\\,s", "\\texttt{weekend.py} prints 2.828 and 2.635\\,ms",
                 "the settled depth printed", "at 1\\,ms the bound is 5.00\\,m/s and nothing passes; at 2.5\\,ms it is exactly 2.00\\,m/s and nothing passes; at 2.6\\,ms it is 1.92\\,m/s and 4\\,\\% of phases pass",
                 "about 0.33\\,s of computation per simulated second at 1\\,ms physics steps and about 1.3\\,s at 0.25\\,ms",
                 "(40.45\\,cm in a minute at 0.01, 404.24 at 0.1", "(0.566 against 0.527 at $c = 40$"):
        assert text in SOL, text


def test_hand_numbers():
    assert round(2 * math.sqrt(1e-5) * 1000, 2) == 6.32 and round(2 * math.sqrt(1e-7) * 1000, 2) == 0.63
    d = (9.81 + math.sqrt(9.81**2 + 196200)) / 10000
    assert round(d, 4) == 0.0453 and round(9.81 / 1e4 * 1000, 2) == 0.98 and round(50 * 9.81, 1) == 490.5 and round(245.25 / 1e4 * 100, 2) == 2.45
    assert [round(100 * (1 - 20 / v), 1) for v in (21, 30, 40, 100)] == [4.8, 33.3, 50.0, 80.0]
    zeta = math.log(2) / math.sqrt(math.pi**2 + math.log(2) ** 2)
    assert round(zeta, 3) == 0.215 and round(zeta * 200, 1) == 43.1
    for n, rate in ((3, 0.75), (5, 0.905), (10, 0.976)):
        a = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
        a[0, 0] = 1
        gs = -np.linalg.solve(np.tril(a), np.triu(a, 1))
        assert round(float(np.abs(np.linalg.eigvals(gs)).max()), 3) == rate
    assert round(0.3683 / 2.7591, 4) == 0.1335 and round((0.0012 / 0.3683) ** (1 / 20), 2) == 0.75
    assert round(math.log(1000) / -math.log(0.975528), -1) == 280 and round(math.log(1000) / -math.log(0.75)) == 24
    assert round(math.sqrt(1600 + 160000), 3) == 401.995 and round((-40 + 401.995) / 20000 * 1000, 2) == 18.10
    assert round(1 / 12 * 100) == 8
    assert round(2 * math.sqrt(0.2 / 1e5) * 1000, 3) == 2.828 and round(math.sqrt(40000 + 8e6), 2) == 2835.49
    assert round((-200 + 2835.49) / 1e6 * 1000, 3) == 2.635 and round((20 + 0.2 * 9.81) / 1e5 * 1000, 4) == 0.2196
    assert round(0.005 / 2 * 1000, 1) == 2.5 and round(100 * (1 - 5 / 5.2), 1) == 3.8
    assert round(math.pi * math.sqrt(0.2 / 1e5) * 1000, 2) == 4.44 and round(1.3 * 1e4 / 3600, 1) == 3.6 and 0.33 * 1e4 / 3600 < 1
    assert round(0.33 * 1e4 * 3600 / 3600 / 1000, 1) == 3.3
    for text in ("$2\\sqrt{10^{-5}} = 6.32$\\,ms", "$2\\sqrt{10^{-7}} = 0.63$\\,ms", "$d = (9.81 + \\sqrt{9.81^2 + 196\\,200}) / 10\\,000 = 0.0453$\\,m",
                 "$d = m g / k = 0.98$\\,mm", "$50 \\times 9.81 = 490.5$\\,N", "$245.25 / 10\\,000 = 2.45$\\,cm",
                 "$1 - 20/21 = 4.8\\,\\%$, $1 - 20/30 = 33\\,\\%$, $1 - 20/40 = 50\\,\\%$, $1 - 20/100 = 80\\,\\%$",
                 "shrinks by 0.75 per sweep", "0.905 for 5 blocks and 0.976 for 10", "about 280 sweeps for 10 blocks instead of 24 for 3",
                 "$h = (-40 + \\sqrt{1\\,600 + 160\\,000}) / 20\\,000 = (-40 + 401.995) / 20\\,000 = 18.10$\\,ms",
                 "$2\\sqrt{m/k} = 2\\sqrt{0.2 / 100\\,000} = 2.828$\\,ms", "(-200 + 2\\,835.49) / 10^6 = 2.635$\\,ms",
                 "$d = (20 + 0.2 \\times 9.81) / 100\\,000 = 0.2196$\\,mm", "$h > 2.5$\\,ms", "$1 - 5/5.2 = 3.8\\,\\%$",
                 "$\\pi\\sqrt{m/k} = 4.44$\\,ms", "about 3.6\\,h on one core", "about 3\\,300 core-hours"):
        assert text in SOL, text
