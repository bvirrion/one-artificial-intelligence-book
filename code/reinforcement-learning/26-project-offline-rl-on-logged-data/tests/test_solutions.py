"""The numbers the solutions quote, recomputed by their scripts. The scripts that train networks take 7 to 21 seconds
each on a quiet laptop; those over 10 seconds are marked reference."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EXERCISES = HERE / "exercises"
SOL = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (HERE.parents[2] / f"parts/reinforcement-learning/solutions/{HERE.name}.tex").read_text()).split())
PINS = {"OMP_NUM_THREADS": "1", "OPENBLAS_CORETYPE": "Haswell", "ATEN_CPU_CAPABILITY": "avx2", "ONEDNN_MAX_CPU_ISA": "AVX2"}


def run(script):
    env = dict(os.environ)
    for k, v in PINS.items():
        env.setdefault(k, v)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


CASES = [
    ("boundary.py", ("targets that cross into another episode: 20 of 10,000 (20 episodes)",
                     "CQL 5 trained on the shifted log: true return 500.0")),
    ("maze_alpha.py", ("CQL alpha 0.01: 12 steps", "CQL alpha 0.1: 12 steps", "CQL alpha 1.0: 12 steps",
                       "CQL alpha 10.0: 30 steps", "fitted Q, untried moves forbidden: 30 steps")),
    ("weekend.py", ("expert naive: 48.5 ( 31.2 to 96.9)", "expert cql1 : 27.1", "expert cql5 : 27.9",
                    "random cql5 : 23.5 ( 22.9 to 23.9)", "random naive: 32.2 ( 31.0 to 33.1)",
                    "of 3,000 updates: 26.0", "the logger's discounted value: random 19.3, medium 67.1, expert 99.3",
                    "random naive: worst-seed estimate 31.0 >= 19.3: ship", "random cql1 : worst-seed estimate 28.8 >= 19.3: ship",
                    "random cql5 : worst-seed estimate 22.9 >= 19.3: ship", "medium cql1 : worst-seed estimate 27.6 < 67.1: refuse",
                    "medium cql5 : worst-seed estimate 28.4 < 67.1: refuse", "expert naive: worst-seed estimate 31.2 < 99.3: refuse",
                    "random naive: truth 89.7, gap -57.5", "medium naive: truth 90.6, gap -61.9",
                    "expert naive: truth 9.0, gap +39.4", "random cql1 : truth 89.0, gap -59.6",
                    "medium cql1 : truth 97.1, gap -68.7", "expert cql1 : truth 99.3, gap -72.2",
                    "random cql5 : truth 91.2, gap -67.8", "medium cql5 : truth 99.2, gap -69.7",
                    "expert cql5 : truth 99.3, gap -71.4")),
]
SLOW = [
    ("share.py", ("random: 1 - noise / 2 = 0.500; the balancer matches 0.499 of the log; the clone agrees with the "
                  "balancer on 0.533", "medium: 1 - noise / 2 = 0.750; the balancer matches 0.745 of the log; the clone "
                  "agrees with the balancer on 0.985", "expert: 1 - noise / 2 = 0.975; the balancer matches 0.972 of the "
                  "log; the clone agrees with the balancer on 0.964")),
    ("size.py", ("seed 0: 1,000 transitions, cloning 500.0, CQL 5 500.0", "seed 1: 1,000 transitions, cloning 500.0, CQL 5 500.0")),
    ("terminals.py", ("expert log + 105 random transitions (4 falls): naive DQN 19.6 and 68.2",
                      "expert log + 510 random transitions (24 falls): naive DQN 155.7 and 86.4")),
    ("fqe_sync.py", ("true discounted return 97.0", "FQE, target copied every 100: 27.7", "FQE, target copied every 10: 98.2")),
]


@pytest.mark.parametrize(("script", "expected"), CASES)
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
    assert round((1 - 0.99**500) / 0.01, 2) == 99.34 and "$(1 - 0.99^{500})/0.01 = 99.34$" in SOL
    assert [round(x - 99.34, 1) for x in (328.0, 379.0, 679.9, 203.6)] == [228.7, 279.7, 580.6, 104.3]
    assert 23 + 1.15 * 29 < 57 < 23 + 1.15 * 30 and "about $n = 30$ more" in SOL
    assert round((1 - 0.99**30) / 0.01, 1) == 26.0 and round((1 - 0.99**300) / 0.01, 1) == 95.1
    assert round(20 / 10_000 * 100, 1) == 0.2
