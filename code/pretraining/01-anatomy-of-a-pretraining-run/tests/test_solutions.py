"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/01-anatomy-of-a-pretraining-run.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off
BUDGET = {"fetch": 20, "extract": 60, "filter": 30, "dedup": 15, "tokenise": 10, "shard": 5, "train": 400,
          "evaluate": 20, "save": 1}
ORDER = list(BUDGET)


def cost(b, i, j):
    return sum(b[k] for k in ORDER[ORDER.index(i) : ORDER.index(j) + 1])


def test_exercises():
    assert round(100 * 7.63 / 13.76, 1) == 55.5 and round(100 * 7.06 / 7.63, 1) == 92.5
    assert round(100 * 6.60 / 7.06, 1) == 93.5 and round(13.76e6 / 3625935, 2) == 3.79
    assert round(math.log(50_000), 2) == 10.82
    seconds = 1.4e12 / (380 * 2048)
    assert round(seconds / 1e6, 2) == 1.80 and round(seconds / 86400, 1) == 20.8
    rate = 6 * 65.2e9 * 380
    assert round(rate / 1e14, 2) == 1.49 and round(rate / 41.98e9, -2) == 3500
    assert round(0.05 * 0.15 + 0.9 * 0.15 + 0.1 * 52.68, 2) == 5.41
    assert round(0.0075 / (52.68 - 0.15), 5) == 0.00014
    assert round(330 % 256) == 74


def test_problem():
    total = sum(BUDGET.values())
    assert total == 561 and round(100 * 400 / total, 1) == 71.3 and round(100 * 140 / total, 1) == 25.0
    assert cost(BUDGET, "extract", "tokenise") == 115 and cost(BUDGET, "extract", "evaluate") == 540
    mult = [cost(BUDGET, s, "evaluate") / BUDGET[s] for s in ORDER[:6]]
    assert mult == [28, 9, 16, 30, 43.5, 85]
    bugs = [("extract", "filter"), ("extract", "evaluate"), ("extract", "evaluate"), ("filter", "filter"),
            ("filter", "evaluate"), ("dedup", "evaluate"), ("tokenise", "tokenise"), ("shard", "evaluate")]
    costs = [cost(BUDGET, i, j) for i, j in bugs]
    assert sum(costs) == 2565 and sum(c for (i, j), c in zip(bugs, costs, strict=True) if j == "evaluate") == 2435
    assert round(100 * 2435 / 2565, 1) == 94.9 and sum(BUDGET[i] for i, _ in bugs) == 270
    assert round(2565 / 561, 1) == 4.6
    assert 6 / 480 == 0.0125 and round(1 / 425, 4) == 0.0024 and 6 / (0.2 * 480) == 0.0625
    big = {k: v * (100 if k == "train" else 10 if k in ORDER[:6] else 1) for k, v in BUDGET.items()}
    assert cost(big, "extract", "evaluate") == 41220 and round(41220 / 600, 1) == 68.7
    assert cost(big, "tokenise", "evaluate") == 40170 and round(40170 / 100, 1) == 401.7
    assert round(0.2 * (41220 - 600)) == 8124 and round(0.5 / 8124, 7) == 6.15e-5


def test_interview():
    flops = 6 * 7e9 * 2e12
    assert flops == 8.4e22 and round(flops / 2e17 / 86400, 1) == 4.9


def test_numbers_are_in_the_solutions():
    for s in ("53.9", "10.051", "3.599", "3.045", "332\\,655", "151", "11.4", "2\\,565"):
        assert s in SOL


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True).stdout


@pytest.mark.reference
def test_exercise_runs():
    assert "14 pages are not valid UTF-8, on 2 sites" in run("charset.py")
    assert "loses 151 characters" in run("charset.py")
    out = run("split_by_page.py")
    assert "trigram 3.042" in out and "332655 val tokens, trigram 3.045" in out
    out = run("uint8_shard.py")
    assert "53.9% of the tokens" in out and "model 10.051" in out
    out = run("sample_clean.py")
    assert "clean model: 0 of 45" in out and "bug extractor: 11.4%" in out
