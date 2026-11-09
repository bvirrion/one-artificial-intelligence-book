"""The numbers the solutions quote, recomputed by their scripts."""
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
    ("unreached.py", ("19 free cells, 18 visited; never visited: [(3, 3)]",
                      "right and down tried in every visited cell: True", "pairs seen 36 = 2 x 18; up and left never: 0")),
    ("optimistic.py", ("true Q at the start 0.698", "Q started at 0.5: greedy return 1; Q at the start 0.698",
                       "Q started at 1.0: greedy return 0; Q at the start 1.000; first moves (0, 0) U",
                       "Q started at 10.0: greedy return 0")),
    ("by_hand.py", ("t 0: cell (0, 0) move D reward -1.0; pi 0.025 beta 0.425; product of ratios 0.059",
                    "t 1: cell (1, 0) move L reward -1.0; pi 0.025 beta 0.075; product of ratios 0.020",
                    "t 2: cell (1, 0) move D reward -1.0; pi 0.925 beta 0.425; product of ratios 0.043",
                    "t 3: cell (2, 0) move R reward -1.0; pi 0.025 beta 0.425; product of ratios 0.003",
                    "discounted return -3.7099; ordinary IS -0.0093; per-decision IS -0.1181")),
    ("fixed_point.py", ("alpha 0.01: fixed point Q [1.0049 1.1562]", "alpha 0.05: fixed point Q [1.022 1.0024]",
                        "alpha 0.20: fixed point Q [1.0645 0.6191]",
                        "alpha 1.00: fixed point Q [ 1.1421 -0.0785], softmax [0.772 0.228]",
                        "turns to the logged one at alpha 0.045")),
    ("fqe_logger.py", ("-15.157 within the grid's 50 steps, -15.705 with no limit",
                       "20 episodes: true -15.157; mean discounted return -16.022; FQE -13.917; per-decision IS -16.022",
                       "200 episodes: true -15.157; mean discounted return -15.407; FQE -15.705",
                       "2000 episodes: true -15.157; mean discounted return -15.308; FQE -15.705; per-decision IS "
                       "-15.308")),
]
SLOW = [
    ("weighted.py", ("horizon 4: true -3.71; per-decision -3.68 +- 0.70; weighted -3.71 +- 0.00",
                     "horizon 8: true -6.73; per-decision -6.71 +- 3.13; weighted -6.73 +- 0.00",
                     "horizon 16: true -7.30; per-decision -7.29 +- 3.56; weighted -8.17 +- 0.83")),
    ("weekend.py", ("V*: always high, V(cool) -2.000, V(hot) -3.000", "thermostat (eps 0): V(cool) -5.684, V(hot) -6.316",
                    "always low: V(cool) -9.000, V(hot) -10.000", "high when cool only: V(cool) -2.000, V(hot) -10.000",
                    "eps 0.1: mu cool-low 0.4737, cool-high 0.052632, hot-low 0.0, hot-high 0.4737; concentrability "
                    "of the optimal policy 17.1", "concentrability of the optimal policy 179.1",
                    "concentrability of the optimal policy 1,799.1",
                    "Q cool [ 0. -0.2], hot [ 0. -1.2]; greedy [0 0]; V(hot) -10.000",
                    "seen [(0, 0), (1, 1)]: greedy [0 1], V(hot) -6.316, error 3.316",
                    "n 10: expected error unconstrained 7.000, constrained 3.1570 (simulated, 2,000 logs: 3.1988); "
                    "approximation 3.316 exp(-n mu) = 3.1533",
                    "n 100: expected error unconstrained 7.000, constrained 2.0035 (simulated, 2,000 logs: 1.9862); "
                    "approximation 3.316 exp(-n mu) = 2.0061",
                    "n 300: expected error unconstrained 7.000, constrained 0.7315 (simulated, 2,000 logs: 0.7278); "
                    "approximation 3.316 exp(-n mu) = 0.7343",
                    "n 1000: expected error unconstrained 7.000, constrained 0.0215 (simulated, 2,000 logs: 0.0282); "
                    "approximation 3.316 exp(-n mu) = 0.0218",
                    "eps 0.001: n mu(cool, high) = 52.6; expected error, constrained 4.75e-23, unconstrained 7.000",
                    "eps 0.0001: n mu(cool, high) = 5.3; expected error, constrained 0.0173",
                    "eps 0.0: n mu(cool, high) = 0.0; expected error, constrained 3.32",
                    "eps 0.01: a log of 1,155 readings (4.0 days)", "eps 0.001: a log of 11,602 readings (40.3 days)",
                    "eps 0.0001: a log of 116,072 readings (403.0 days)",
                    "one simulated year at eps 0.0001: cool-high seen 4 times, against n mu = 5.3")),
    ("terminals.py", ("0 random episodes: 10,000 transitions, 0 terminal; mean Q on the good log 380.7, 1717.2, 1415.5; "
                      "return 9.5, 9.2, 9.5",
                      "10 random episodes: 10,261 transitions, 10 terminal; mean Q on the good log 40.8, 41.1, 41.0; "
                      "return 498.6, 500.0, 500.0",
                      "100 random episodes: 12,179 transitions, 100 terminal; mean Q on the good log 48.8, 45.3, 43.8; "
                      "return 255.6, 333.4, 325.7")),
    ("network.py", ("seed 0: loss 0.0000; Q - true Q on tried pairs +3.56, on untried +5.07 (largest +7.28); greedy "
                    "return -50", "seed 1: loss 0.0000; Q - true Q on tried pairs +4.00, on untried +5.48 (largest "
                    "+7.72)", "seed 3: loss 0.0000; Q - true Q on tried pairs +3.53, on untried +5.04 (largest +7.15)",
                    "seed 4: loss 0.0000; Q - true Q on tried pairs +3.94, on untried +5.26 (largest +7.62); greedy "
                    "return -50")),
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
    import numpy as np
    assert 2 * 18 == 36 and 25 - 5 - 1 == 19
    products = np.cumprod([0.025 / 0.425, 0.025 / 0.075, 0.925 / 0.425, 0.025 / 0.425])
    assert [round(x, 4) for x in products] == [0.0588, 0.0196, 0.0427, 0.0025]
    assert round(-(products * 0.95 ** np.arange(4)).sum(), 4) == -0.1181
    assert round(-3.7099 * products[-1], 4) == -0.0093
    assert round(-1.2 / (1 - 0.81), 3) == -6.316 and round(0.9 * -1.2 / (1 - 0.81), 3) == -5.684
    assert round(-3 + 6.316, 3) == 3.316 and 0.5025 ** 10 < 0.0011 and round(0.5025 ** 10, 3) == 0.001
    assert 365 * 24 * 12 == 105_120 and 60 // 5 == 12 and "105\\,120" in SOL
    assert round(2179 / 12179, 2) == 0.18 and 12179 - 10000 == 2179 and "18\\% of the log" in SOL
    assert round(-8.17 + 7.30, 2) == -0.87 and round(0.83 / 3.56, 2) == 0.23
