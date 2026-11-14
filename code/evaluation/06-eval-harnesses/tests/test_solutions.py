"""Every numerical answer in the solutions file, recomputed. Scripts that load the models are `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/06-eval-harnesses.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_exercises():
    spreads = {"B": 0.588, "A": 0.842, "B-lora": 0.097, "B-mask": 0.578}
    gaps = {("B", "A"): 0.270, ("B", "B-lora"): 0.382, ("B", "B-mask"): 0.203, ("A", "B-lora"): 0.422,
            ("A", "B-mask"): 0.187, ("B-lora", "B-mask"): 0.345}
    above = {p for p, g in gaps.items() if min(spreads[p[0]], spreads[p[1]]) > g}
    assert above == {("B", "A"), ("B", "B-mask"), ("A", "B-mask")}
    assert round(0.011 / math.sqrt(5), 4) == 0.0049 and math.ceil((0.011 / 0.002) ** 2) == 31
    gaps_by_seed = [-0.010, -0.008, 0.030, 0.003, 0.007]
    m, s = mean(gaps_by_seed), stdev(gaps_by_seed)
    assert round(m, 3) == 0.004 and round(s, 3) == 0.016 and round(s / math.sqrt(5), 3) == 0.007
    assert round(m / (s / math.sqrt(5)), 1) == 0.6 and "$t \\approx 0.6$" in SOL


def test_problem_arithmetic():
    assert 43 - 33 == 10 and round(10 / 600, 4) == 0.0167
    assert round(0.0133 * 600) == 8 and round(0.002 * 600) == 1
    assert round(0.858 - 0.762, 3) == 0.096  # printed 0.097 from unrounded 0.8583 - 0.7617
    assert round(0.8583 - 0.7617, 3) == 0.097 and round(0.8417 - 0.7617, 3) == 0.080
    assert round(0.7917 - 0.7617, 3) == 0.030 and round(0.0300 / 0.0167, 1) == 1.8
    assert round(0.8583 - 0.7717, 3) == 0.087 and round(0.8417 / 0.01667, 1) == 50.5
    assert "0.030 / 0.0167 = 1.8" in SOL and "0.842 / 0.0167 = 50.5" in SOL


@pytest.mark.reference
def test_exercise_scripts():
    out = run("one_shot.py")
    assert "echo 'Repeat: checking' B 0.702 A 0.613 B - A +0.088" in out
    assert "first_letter 'First letter of sixty' B 0.770" in out and "B - A +0.028" in out
    out = run("duplicates.py")
    assert "shares: 131 in 53 distinct requests" in out and "served another item's reply: 12" in out
    assert "keyed on item score 0.762 keyed on request score 0.768" in out
    out = run("max_new.py")
    assert "chat max_new 2 score 0.518 cut 347" in out and "chat max_new 8 score 0.858 cut 1" in out
    assert "system max_new 8 score 0.608 cut 16" in out and "system max_new 12 score 0.610 cut 0" in out
    out = run("batch_key.py")
    assert "batch 1, cache=True score 0.762 replies equal to batch 64's: 600 of 600" in out
    assert "batch 1, cache=False score 0.782 replies equal to batch 64's: 460 of 600" in out
    out = run("format_pairs.py")
    assert "B-lora system - chat -0.055 [-0.089, -0.021] p 0.00145" in out
    assert "B-lora one-shot - chat -0.097 [-0.129, -0.065]" in out and "compare: cannot compare" in out
    out = run("audit.py")
    assert "parser contains 0.845 0.828 +0.017 -0.013 -0.013" in out
    assert "weights bf16 0.860 0.842 +0.018 +0.002 +0.000" in out
    assert "t=0.7 seed 2 0.792 0.762 +0.030 -0.067 -0.080" in out
    assert "format system 0.270 0.000 +0.270 -0.588 -0.842" in out
