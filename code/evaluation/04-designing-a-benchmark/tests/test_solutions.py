"""Every numerical answer in the solutions file, recomputed. Scripts that load the models are `reference`."""
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/04-designing-a-benchmark.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_exercises():
    assert round(statistics.correlation([1, 1, 0, 0, 0], [10, 20, 30, 40, 50]), 3) == -0.866
    assert round(2 * 0.9 / 1.9, 3) == 0.947 and round(0.45 / 0.55, 3) == 0.818
    r = 2 * 0.9 / 1.9
    assert round(0.25 * r / (1 - 0.75 * r), 3) == 0.818 and "0.9474" in SOL

    def p(t):
        return 1 / (1 + math.exp(-1.5 * (t + 1)))

    assert round(p(-3), 3) == 0.047 and round(p(1), 3) == 0.953
    assert round(2.25 * p(-3) * (1 - p(-3)), 3) == 0.102 and 2.25 / 4 == 0.5625


def test_problem_arithmetic():
    assert 185 / 400 == 0.4625 and 186 / 400 == 0.465 and round(400 / 185, 1) == 2.2
    assert round(0.25 * 0.986 / (1 - 0.75 * 0.986), 3) == 0.946
    assert round(0.045 / 2.802 * 20, 2) == 0.32 and round((2.802 * 0.32 / 0.02) ** 2, -2) == 2000
    assert round(0.028 / math.sqrt(5), 3) == 0.013 and round((1.96 * 0.028 / 0.01) ** 2) == 30


@pytest.mark.reference
def test_exercise_scripts():
    out = run("dead_items.py")
    assert "with probability 0.0: none 104, all 22, live 274; scores 0.105 to 0.627, on live items 0.073 to 0.836" in out
    assert "with probability 0.3: none 213, all 17, live 170; scores 0.072 to 0.380, on live items 0.071 to 0.794" in out
    assert "with probability 0.6: none 292, all 6, live 102; scores 0.035 to 0.203, on live items 0.078 to 0.735" in out
    out = run("flips.py")
    assert "B-lora B-mask gap 0.004 orders differ on 0.63" in out and "B A gap 0.010 orders differ on 0.56" in out
    assert "gap under 0.02: 3, mean flip rate 0.55; gap over 0.05: 54, mean flip rate 0.012" in out
    out = run("information.py")
    assert "ability -4: information 23.6 standard error 0.21" in out and "ability +1: information 92.2" in out
    assert "live items: 185, median b -0.88; abilities -3.55 to -0.02" in out
    out = run("irt_population.py")
    assert "5 models: sample mean 0.0213 IRT estimate 0.0186" in out
    assert "8 models: sample mean 0.0295 IRT estimate 0.0179" in out
    assert "11 models: sample mean 0.0243 IRT estimate 0.0216" in out
    out = run("drift.py")
    assert "seed 3: drawn again +0.029 new words -0.045 new words - drawn again -0.073" in out
    assert "mean effect of the words -0.027, spread between seeds 0.028" in out
    out = run("budget.py")
    assert "live items: 185 in draw 1, 186 in draw 2" in out and "100 items: any 0.964 live only 0.984" in out
    assert "150 items: any 0.979 live only 0.988" in out
    assert "B2400 -> B3200: gain +0.003 detectable 0.045" in out
