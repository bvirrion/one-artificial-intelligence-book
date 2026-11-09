"""The numbers the solutions quote, recomputed by their scripts. The DQN, MAML and options sweeps take one to three
minutes each and are marked reference."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EXERCISES = HERE / "exercises"
SOL = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (HERE.parents[2] / f"parts/reinforcement-learning/solutions/{HERE.name}.tex").read_text()).split())


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


FAST = [
    ("chance.py", ("5 bits: simulated 0.13145 of 387,640; exact 0.13135; union bound n / (2^n - 1) = 0.16129",
                   "12 bits: simulated 0.00270 of 399,898; exact 0.00267; union bound n / (2^n - 1) = 0.00293")),
    ("relabel.py", ("rewarded relabels: 3 of 6; the final strategy stores 3 relabels, of which 1 rewarded",)),
    ("distances.py", ("shortest path 16 steps; under the noise, mean 31.6 steps, mean of 0.9^(steps - 1) 0.056",
                      "0.404 = 0.9^8.6; 0.040 = 0.9^30.6; 0.037 = 0.9^31.3")),
    ("options_only.py", ("goal (9, 9), options only, 5 seeds: steps per episode, episodes 1-10 146.5, 251-300 76.1",
                         "goal (7, 9), options only, 5 seeds: steps per episode, episodes 1-10 58.7, 251-300 33.9")),
    ("held_out.py", ("every_goal False: left goals solved 21 of 21; right goals solved 0 of 21; right-goal table entries "
                     "ever updated 0 of 21",
                     "every_goal True : left goals solved 21 of 21; right goals solved 21 of 21; right-goal table "
                     "entries ever updated 21 of 21")),
]
SLOW = [
    ("bad_options.py", ("corner options , 10 seeds: steps per episode, episodes 1-10 1717.3, 251-300 74.4",
                        "primitives only, 10 seeds: steps per episode, episodes 1-10 633.2, 251-300 45.5")),
    ("maml_seeds.py", ("MAML : after 1 step [1.245 1.516 3.35 ], mean 2.037; after 10 steps [1.041 1.137 4.45 ], mean 2.209",
                       "first-order: after 1 step [1.821 1.27 2.117], mean 1.736")),
    ("k_sweep.py", ("k = 1: success 0.818; rewarded transitions 11,227", "k = 4: success 0.720; rewarded transitions 43,945",
                    "k = 16: success 0.639; rewarded transitions 53,739")),
    ("weekend.py", ("expected rewarded relabels with k = 4: 9.333",
                    "20 bits: exact 1.807e-05, bound 1.907e-05, ratio 0.9473, 1 / (1 + 1/n) = 0.9524; episodes for 10 "
                    "expected rewards 5.53e+05",
                    "40 bits: exact 3.545e-11, bound 3.638e-11, ratio 0.9743, 1 / (1 + 1/n) = 0.9756; episodes for 10 "
                    "expected rewards 2.82e+11",
                    "k H_20 = 4 x 3.5977 = 14.39; simulated, 20 different bits: 14.40",
                    "simulated, 20 random flips: 14.85 rewarded relabels an episode",
                    "rewarded 43,945 = relabels 43,506 + own goal 439; mean episode 18.43 flips; relabels an episode "
                    "21.75; revisited states an episode 8.66",
                    "future k = 4: 22.0 in the run")),
]


@pytest.mark.parametrize(("script", "expected"), FAST)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_slow_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


def test_hand_numbers():
    assert round(4 * (2 / 4 + 1 / 3 + 1 / 2 + 1), 3) == 9.333 and round(4 * (1 / 4 + 1 / 3 + 1 / 2 + 1), 3) == 8.333
    assert "and the total 8.333" in SOL
    assert round(sum(1 / j for j in range(1, 21)), 4) == 3.5977 and round(4 * 3.5977, 2) == 14.39
    assert round(1.81e-5 * 1e6) == 18 and round(22.0 / 1.81e-5, -5) == 1.2e6 and "about a million times more" in SOL
    assert round(1 / (2**5 - 1) * 5, 5) == 0.16129
    assert math.isclose(43506 + 439, 43945)
