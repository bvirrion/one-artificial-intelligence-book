"""Every number in chapter 13's solutions that does not depend on the machine, recomputed; the reference tests run
the exercise scripts and check what they print (all are exact but ex3 and ex5, whose digits are times, and ex8,
whose bytes depend on the kernel)."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/inference/solutions/13-disaggregated-serving.tex").read_text(encoding="utf8").split())
T_A, PER_TOKEN, KV = 13.4e9 / 2039e9, 13.4e9 / 156e12, 524_288


def test_exercise_2_arithmetic():
    gqa = 2 * 32 * 8 * 128 * 2
    assert gqa == 131_072 and 4096 * gqa == 536_870_912
    assert round(1000 * 4096 * gqa / (25e9 / 8), 1) == 171.8 and round(1000 * 4096 * gqa / 25e9, 1) == 21.5
    prefill = T_A + 4096 * PER_TOKEN
    assert round(1000 * prefill, 1) == 358.4 and round(4096 * gqa / prefill * 8 / 1e9, 1) == 12.0
    assert round(4 * 4096 * gqa / prefill * 8 / 1e9, 1) == 47.9 and "47.9\\,Gb/s" in SOL


def test_exercise_8_arithmetic():
    assert 8 + 4096 * 67 < 275_307 < 8 + 4096 * 68 and 8 + 4096 * 100 == 409_608
    assert 2_707_456 // 4096 == 661 and round(2_707_456 / KV, 1) == 5.2 and "6-token prompt" in SOL


def test_problem_arithmetic():
    crossover = (0.2 - T_A) / PER_TOKEN
    assert round(crossover) == 2252 and round(crossover / 256) == 9 and round((0.45 - T_A) / PER_TOKEN) == 5162
    assert round(crossover * KV / 0.2 / 1e9, 1) == 5.9 and round(crossover * KV / 0.2 * 8 / 1e9) == 47
    assert round((0.2 - T_A) / (PER_TOKEN / 2)) == 4504 and round(4504 / 256) == 18


def test_interview_arithmetic():
    n = 2000 * KV
    assert round(1000 * n / 25e9) == 42 and round(1000 * n / 600e9, 1) == 1.7 and round(1000 * n / 3.125e9) == 336


def run(script, *args):
    cmd = ["bash", str(EXERCISES / script)] if script.endswith(".sh") else [sys.executable, str(EXERCISES / script)]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=EXERCISES, check=True).stdout


@pytest.mark.reference
def test_exercise_1_reference():
    out = run("ex1_ridge.py")
    assert "B=1: 1.0  B=16: 16.0  B=64: 63.8  B=256: 253.4  B=1024: 983.9" in out and "ridge: 154" in out
    assert "B=1: 1.0  B=16: 10.1  B=64: 18.4  B=256: 23.2  B=1024: 24.9" in out and "grows: 25.5" in out


@pytest.mark.reference
def test_exercise_4_reference():
    for line in run("ex4_layerwise.py").splitlines()[1:]:
        prompt, gbps, _, serial, layer, g_serial, g_layer, co = line.split()
        cells = [f"{int(prompt):,}".replace(",", "\\,"), f"{gbps}\\,Gb/s", serial, layer, g_serial, g_layer, co]
        assert " & ".join(cells) in SOL


@pytest.mark.reference
def test_exercise_6_reference():
    for line in run("ex6_ratio.py").splitlines()[1:]:
        prompt, *cells = line.split()
        assert f"{int(prompt):,}".replace(",", "\\,") + " & " + " & ".join(cells) in SOL


@pytest.mark.reference
def test_exercise_7_reference():
    for line in run("ex7_gap_limit.py").splitlines()[1:]:
        *_, prompt, co, split, _ = line.split()
        assert f"{co} / {split}" in SOL


@pytest.mark.reference
def test_problem_reference():
    out = run("pb_split.py")
    assert "prefill of 4096:  358.4 ms" in out and "from 2560 tokens, a ratio of 10" in out
    assert "25 Gb/s: never here" in out
    for line in out.split("== Part III")[1].split("== Part IV")[0].splitlines()[2:]:
        prompt, ratio, *cells = line.split()
        assert f"{int(prompt):,}".replace(",", "\\,") + f" & {ratio} & " + " & ".join(cells) in SOL
