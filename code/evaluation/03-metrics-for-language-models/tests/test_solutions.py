"""Every numerical answer in the solutions file, recomputed. Scripts that load the cached models are `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/03-metrics-for-language-models.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
sys.path.insert(0, str(HERE / "steps"))
from bleu import bleu  # noqa: E402


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True, check=True)
    return " ".join(out.stdout.split())


def f1(reply, target):
    common = sum(min(reply.split().count(w), target.split().count(w)) for w in set(reply.split()))
    p, r = common / len(reply.split()), common / len(target.split())
    return 2 * p * r / (p + r) if common else 0.0


def test_hand_exercises():
    assert round(f1("dated sup slows", "donors sup shows"), 2) == 0.33
    assert round(f1("cown nets sup", "cow sup nets"), 2) == 0.67
    ref = "the sum of 47 and 38 is 85"
    assert round(bleu(["the sum of 47 and 38 is 86"], [ref]), 3) == 0.841
    assert round(math.exp(1 - 8 / 4), 3) == 0.368 and round(bleu(["the sum is 85"], [ref], n_max=2), 3) == 0.300
    assert math.comb(17, 5) == 6188 and math.comb(20, 5) == 15504
    assert round(1 - 6188 / 15504, 3) == 0.601 and round(1 - 0.85 ** 5, 3) == 0.556
    assert round(1 - 0.8 ** 5, 3) == 0.672 and "1 - 0 = 1" in SOL


def test_problem_arithmetic():
    L = (232 * 5 + 168 * 4) / 400
    assert L == 4.58 and "1\\,832/400 = 4.58" in SOL
    assert round(0.342 ** L, 4) == 0.0073 and round(0.606 ** L, 3) == 0.101
    assert round(0.606 / 0.342, 2) == 1.77 and round(0.606 ** L / 0.342 ** L, 1) == 13.7
    assert round(L * 0.3 ** (L - 1), 3) == 0.062 and round(L * 0.9 ** (L - 1), 2) == 3.14
    assert round(0.1 ** (1 / L), 3) == 0.605 and round(0.5 ** (1 / L), 3) == 0.860
    assert round(0.1 ** (1 / 9), 3) == 0.774
    assert round(math.sqrt(0.155 * 0.845 / 400), 3) == 0.018 and round(math.sqrt(0.0025 * 0.9975 / 400), 4) == 0.0025
    assert round(-0.7703 - -1.3880, 3) == 0.618 and round(0.693 - 0.646, 3) == 0.047
    assert round(59 / 5, 1) == 11.8 and round(0.728 / 0.252, 2) == 2.89 and round(0.843 / 0.480, 2) == 1.76


@pytest.mark.reference
def test_exercise_scripts():
    out = run("normalise_audit.py")
    assert "train exact 0.838 normalised 0.838 careful 0.838 normalised gains 1 items, loses 0" in out
    assert "new exact 0.117 normalised 0.118 careful 0.118 normalised gains 9 items" in out
    assert "'intoc]' for 'intoc'" in out and "'funding.' for 'funding'" in out
    assert "careful('a') = 'a' careful('-25') = '-25'" in out
    out = run("long_options.py")
    assert "total right 0.905 the word 0.095 the plural twice 0.000" in out
    assert "per token right 0.915 the word 0.085 the plural twice 0.000" in out
    assert "right 5.47 word 4.68 twice 9.90" in out
    out = run("passk_temperature.py")
    assert "temperature 0.5 pass@1 0.236 pass@10 0.456" in out and "temperature 1.0 pass@1 0.154 pass@10 0.473" in out
    assert "temperature 1.5 pass@1 0.094 pass@10 0.430" in out
    out = run("digit_positions.py")
    assert "updates 500 positions (leading first) 0.98 0.72 0.10 0.16 0.13 product 0.001 exact 0.003" in out
    assert "updates 1000 positions (leading first) 0.99 0.83 0.75 0.81 0.95 product 0.473 exact 0.472" in out
    assert "updates 1500 positions (leading first) 0.98 0.84 0.88 0.90 0.98 product 0.646 exact 0.693" in out
    assert "updates 3000 positions (leading first) 0.99 0.95 0.95 0.99 1.00 product 0.891 exact 0.892" in out
    out = run("desk_sizes.py")
    assert "small exact 0.042 token F1 0.480 BLEU-2 0.252" in out and "base exact 0.492 token F1 0.843 BLEU-2 0.728" in out
    out = run("mirage.py")
    assert "L = 4.580 digits on average; 232 of 400 sums have 5" in out
    assert "updates 700 p 0.606 p^L 0.101 exact 0.155" in out and "updates 2000 p 0.758 p^L 0.282 exact 0.427" in out
    assert "updates 3000 p 0.935 p^L 0.734 exact 0.755" in out
    assert "first checkpoint with exact >= 0.1: 700 updates, p 0.606, exact 0.155" in out
    assert "p needed for p^L = 0.1: 0.605; for 0.5: 0.860" in out
