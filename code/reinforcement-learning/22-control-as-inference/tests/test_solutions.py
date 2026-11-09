"""The numbers the solutions quote, recomputed by their scripts. All of them are exact tables and run in under a second."""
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
    ("counting.py", ("-6: 4060, -5: 20, -4: 16", "['DRRRR', 'LRRRR', 'RDRRR', 'RRDRR', 'RRRDR']")),
    ("scale.py", ("c = 0.1: largest policy difference 5.6e-16; V scaled by c: True",
                  "c = 10.0: largest policy difference 6.7e-16; V scaled by c: True",
                  "c = 1000.0: largest policy difference 7.8e-16; V scaled by c: True")),
    ("by_hand.py", ("V(goal) = 1.3863", "V(1, 3) = 0.3863", "Q = [-0.6137 0.3863 -0.6137 -0.6137]; policy [0.1749 "
                    "0.4754 0.1749 0.1749]")),
    ("prior.py", ("shifted reward: 1.8e-15", "with the prior [0.038 0.743 0.176 0.044]; uniform [0.202 0.385 0.207 0.207]")),
    ("slip_sweep.py", ("break-even slip 0.1264",
                       "slip 0.12: ice path -5.911; exact inference -5.911, fixed dynamics -5.915; exact steps on the "
                       "ice with 1.000, fixed with 0.984",
                       "slip 0.13: ice path -6.049; exact inference -6.049, fixed dynamics -6.045; exact steps on the "
                       "ice with 1.000, fixed with 0.942",
                       "slip 0.20: ice path -6.928; exact inference -6.928, fixed dynamics -6.002; exact steps on the "
                       "ice with 1.000, fixed with 0.004",
                       "slip 0.80: ice path -9.952; exact inference -9.952, fixed dynamics -6.000; exact steps on the "
                       "ice with 1.000")),
    ("enumerate_slips.py", ("alpha 0.3: by enumeration 1.899347e-01; by the backward messages 1.899347e-01",
                            "alpha 1.0: by enumeration 2.893419e-01; by the backward messages 2.893419e-01")),
    ("robust.py", ("alpha 0.01: return on the dry grid -4.000, on the icy grid -7.942, loss 3.942",
                   "alpha 0.30: return on the dry grid -4.048, on the icy grid -7.958, loss 3.910",
                   "alpha 0.50: return on the dry grid -4.229, on the icy grid -8.009, loss 3.780",
                   "alpha 1.00: return on the dry grid -6.106, on the icy grid -8.604, loss 2.499",
                   "best possible on the icy grid -6.000")),
    ("soft_q.py", ("largest gap 0.175", "against exact inference: largest gap 3.868",
                   "samples -4.272, fixed -4.273, exact -1.817")),
    ("weekend.py", ("mean of risky -9.000, variance 9.000",
                    "alpha 0.1: exact value of risky -0.2303; optimism gap 8.7697; variance / (2 alpha) 45.0000; "
                    "posterior p(jackpot) 1.0000; p(risky): exact 0.9995, fixed 0.0000",
                    "alpha 1.0: exact value of risky -2.3022; optimism gap 6.6978; variance / (2 alpha) 4.5000; "
                    "posterior p(jackpot) 0.9996; p(risky): exact 0.2138, fixed 0.0003",
                    "alpha 3.0: exact value of risky -6.0724; optimism gap 2.9276; variance / (2 alpha) 1.5000; "
                    "posterior p(jackpot) 0.7570; p(risky): exact 0.1557, fixed 0.0650",
                    "alpha 10.0: exact value of risky -8.4143; optimism gap 0.5857; variance / (2 alpha) 0.4500; "
                    "posterior p(jackpot) 0.2320; p(risky): exact 0.3227, fixed 0.3100",
                    "alpha 100.0: exact value of risky -8.9538; optimism gap 0.0462; variance / (2 alpha) 0.0450; "
                    "posterior p(jackpot) 0.1094; p(risky): exact 0.4801, fixed 0.4800",
                    "exp(-10) = 4.54e-05; fixed when p > 0.90", "p 1e-05: exact value of risky -1.1513",
                    "p 5e-05: exact value of risky -0.9903", "p 1e-04: exact value of risky -0.9210",
                    "exact: takes risky with 0.6878; expected return -7.1891",
                    "fixed: takes risky with 0.0000; expected return -1.0000",
                    "gap decreasing in alpha on 0.01 to 1,000: True")),
]


@pytest.mark.parametrize(("script", "expected"), FAST)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


def test_hand_numbers():
    assert 4**2 == 16 and 5 * 4 == 20 and 4**6 - 16 - 20 == 4060
    assert round(math.log(4), 4) == 1.3863 and round(math.exp(0.3863) / (math.exp(0.3863) + 3 * math.exp(-0.6137)), 4) == 0.4754
    assert round(1 - (2 / 3) ** (1 / 3), 4) == 0.1264 and "$q < 1 - (2/3)^{1/3} = 0.1264$" in SOL
    assert round(-4 + 0.1 * math.log(0.343), 3) == -4.107 and round(-4.107 + 7.942, 3) == 3.835
    assert round(6 * 0.1 * math.log(4), 3) == 0.832 and round(-4 + 0.1 * math.log(0.343) + 0.6 * math.log(4), 3) == -3.275
    assert round(math.exp(-10), 7) == 4.54e-05 and "$p > e^{-10} = 4.54 \\times 10^{-5}$" in SOL
    assert round(0.1 * math.log(0.1), 4) == -0.2303 and 1 - 1 / 10 == 0.9
    assert round(-3.275 + 7.942, 1) == 4.7 and "Of the 4.7 between" in SOL
