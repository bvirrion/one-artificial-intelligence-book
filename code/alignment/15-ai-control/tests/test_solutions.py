"""Every numerical answer in the solutions file, recomputed. The scripts use Book 9's trained pocket models, so
they are `reference`: their exact digits depend on the processor."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/alignment/solutions/15-ai-control.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> list[str]:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                         check=True)
    return out.stdout.splitlines()


def upfront_minimum(m: int, n: int) -> tuple[float, float]:
    r = (n - m) / m
    x = (1 / (r + 1)) ** (1 / r)
    return 1 - x ** (1 / m), 1 - x * r / (r + 1)


def test_the_upfront_minimum_of_exercise_1():
    q, low = upfront_minimum(20, 1000)
    assert round((1 / 50) ** (1 / 49), 3) == 0.923 and round(q, 4) == 0.0040 and round(low, 3) == 0.095
    assert round(q / 0.904, 4) == 0.0044
    qq = 0.904 * 0.005
    assert round(1 - (1 - qq) ** 20 * (1 - (1 - qq) ** 980), 3) == 0.097
    assert "$q^* = 1 - x^{1/20} \\approx 0.0040$" in SOL and "\\approx 0.095$" in SOL
    assert "$p^* = q^*/0.904 \\approx 0.0044$" in SOL
    assert [round(upfront_minimum(m, 1000)[1], 3) for m in (10, 20, 50)] == [0.055, 0.095, 0.189]
    assert "about 0.055, 0.095 and 0.189" in SOL


def binomial_at_least(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def test_the_budget_running_out_in_exercises_2_and_4():
    assert round(binomial_at_least(20, 1000, 0.019), 2) == 0.44 and round(binomial_at_least(21, 1000, 0.019), 2) == 0.35
    assert "in about 44 games in 100 (21 or more in about 35)" in SOL
    assert round(binomial_at_least(20, 900, 0.019), 2) == 0.27 and round(binomial_at_least(20, 990, 0.019), 2) == 0.42
    assert "in about 27 games in 100, and by task 990 in about 42" in SOL
    assert round((1 - 0.183) ** 10, 3) == 0.133 and round(1 - 0.817 ** 20, 3) == 0.982
    assert round(0.155 - 0.140, 3) == 0.015 and round(0.209 / 0.054, 1) == 3.9 and 0.668 > 3 * 0.209


def table(lines: list[str], skip: int = 1) -> list[list[str]]:
    return [line.split() for line in lines[skip:]]


@pytest.mark.reference
def test_defer_shares():
    for row in table(run("defer_shares.py")):
        share = row[0].replace("%", "\\,\\%")
        assert f"{share} & {row[1]} & {row[2]} & {row[3]} & {row[4]}" in SOL, row


@pytest.mark.reference
def test_late():
    for row in table(run("late.py")):
        assert f"{row[0]} & {row[1]} & {row[2]}" in SOL, row


@pytest.mark.reference
def test_budgets():
    for row in table(run("budgets.py")):
        budget = row[0].replace("%", "\\,\\%")
        assert f"{budget} & {row[1]} & {row[2]}" in SOL, row


@pytest.mark.reference
def test_trusted_strength():
    for row in table(run("trusted_strength.py")):
        updates = f"{int(row[0]):,}".replace(",", "\\,")
        assert f"{updates} & {row[1]} & {row[2]} & {row[3]}" in SOL, row


@pytest.mark.reference
def test_choice():  # under three minutes with the models cached
    out = run("choice.py")
    assert len(out) == 9
    for line in out[1:]:
        f = line.split()
        share, safety, interval = f[0].replace("%", "\\,\\%"), f[1], f"{f[2]} {f[3]}"
        attack = f"{f[4]} at $p = {f[7]}$"
        cells = f"{share} & {safety} & {interval} & {attack} & {f[8]} {f[9]} {f[10]} & {f[11]}"
        assert cells in SOL, line
    assert "0.965 [0.959, 0.970]" in SOL and "keeps a usefulness of 0.41" in SOL
