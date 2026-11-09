"""Every numerical answer in the solutions file, recomputed."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/language-models/solutions/01-from-n-grams-to-language-models.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def test_exercises():
    assert round(math.log(27), 3) == 3.296 and round(math.log2(27), 2) == 4.75
    assert round(2.379 / math.log(2), 2) == 3.43
    assert round(545.1 / 554.9, 4) == 0.9823 and round(0.1 / 554.9, 5) == 0.00018
    assert round(76 * 0.1 / 554.9, 4) == 0.0137 and round(2 / 547, 4) == 0.0037
    assert 79**5 == 3_077_056_399 and round(80510 / 79**5 * 1e5, 1) == 2.6
    assert round(math.log(12), 3) == 2.485 and round(math.log(12) / 2, 3) == 1.242
    assert round(math.exp(math.log(12) / 2), 2) == 3.46 and round(math.log2(12) / 2, 2) == 1.79
    assert round(2 - math.log2(12) / 2, 2) == 0.21


def test_where_the_loss_goes_sums():
    assert round(0.065 + 0.156, 3) == 0.221
    assert round(0.162 + 0.246, 3) == 0.408
    assert round(0.454 + 0.233, 3) == 0.687


def test_weekend_part_one():
    k, v = 0.5, 5
    p = [(2 + k) / (4 + k * v), (0 + k) / (2 + k * v), (1 + k) / (4 + k * v)]
    assert [round(x, 4) for x in p] == [0.3846, 0.1111, 0.2308]
    loss = -sum(map(math.log, p)) / 3
    assert round(loss, 4) == 1.5397 or round(loss, 3) == 1.540
    assert round(math.exp(loss), 2) == 4.66


def test_weekend_part_two_and_three():
    assert round(10.79 / 4.95, 2) == 2.18
    assert round(11.63 / 10.79, 2) == 1.08 and round(26.30 / 4.95, 1) == 5.3
    assert round(510_496 / 63_812, 1) == 8.0
    assert round(math.log(510_496, 8), 2) == 6.32
    assert round(5 - math.log(510_496, 8), 2) == -1.32
    assert round(math.log(7.3e6, 8), 2) == 7.60
    assert round(7.60 - 1.32, 1) == 6.3
    assert round(34084 / 10005, 1) == 3.4
    assert round(math.log(93) - math.log(79), 3) == 0.163


@pytest.mark.reference
def test_reference_scripts():
    env_py = sys.executable
    done = subprocess.run([env_py, str(HERE / "exercises/runs_out_base.py")], capture_output=True, text=True, check=True)
    assert "n=5 contexts   169518 val perplexity 4.389" in done.stdout
    done = subprocess.run([env_py, str(HERE / "exercises/em_weights.py")], capture_output=True, text=True, check=True)
    assert "held-out half 4.193" in done.stdout
    done = subprocess.run([env_py, str(HERE / "exercises/k_on_the_report.py")], capture_output=True, text=True, check=True)
    assert "n=5 mean optimism 0.0038, largest 0.0209" in done.stdout
    done = subprocess.run([env_py, str(HERE / "exercises/where_the_loss_goes.py")], capture_output=True, text=True, check=True)
    assert "0.931 of positions, mean loss  1.339" in done.stdout and "0.281 of positions" in done.stdout
    done = subprocess.run([env_py, str(HERE / "exercises/runs_out.py")], capture_output=True, text=True, check=True)
    assert "first half instead of last half: n=2 10.99, n=4 6.00" in done.stdout
