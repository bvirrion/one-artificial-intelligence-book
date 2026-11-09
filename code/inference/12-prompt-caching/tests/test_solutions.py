"""Every number in chapter 12's solutions that does not depend on the machine, recomputed; the numbers taken from a
measured output are checked against that output; the reference tests run the exercise scripts and check what they
print (all are exact but ex8, whose digits are times)."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/inference/solutions/12-prompt-caching.tex").read_text(encoding="utf8").split())


def test_exercise_1_prediction_and_capture():
    assert f"{1.391 + 0.0743 * 104:.2f}" == "9.12" and f"{1.391 + 0.0743 * 12:.2f}" == "2.28"
    out = (HERE / "outputs" / "s01_hit_by_hand.txt").read_text(encoding="utf8")
    cold, warm = re.search(r"TTFT cold ([\d.]+) ms, warm ([\d.]+) ms", out).groups()
    assert f"measured {cold}\\,ms and {warm}\\,ms" in SOL
    rows = [[float(x) for x in line.split(",")] for line in
            (ROOT / "figdata/inference/12-prompt-caching/measured_ttft.csv").read_text().split()[1:]]
    rise = rows[-1][1] - rows[0][1]
    assert round(rise, 1) == 2.8 and round(rise / 96, 2) == 0.03 and "rises by about 2.8\\,ms over 96 tokens" in SOL


def test_exercise_2_costs():
    one = 2000 * 3e-6
    assert round(one, 3) == 0.006 and round(5 * one, 3) == 0.030 and round(5 * 1.25 * one, 4) == 0.0375
    assert round(2 * one + 4 * 0.1 * one, 4) == 0.0144 and round(1.25 * one + 4 * 0.1 * one, 4) == 0.0099


def test_problem_formulas():
    assert round((1.25 - 1) / 0.9, 2) == 0.28 and round(1 / 0.9, 2) == 1.11
    assert round(100 * 0.25 / 1.15, 1) == 21.7 and round(100 * 1 / 1.9, 1) == 52.6
    assert round(100 * (0.604 * 0.1 + 0.396 * 1.25), 1) == 55.5 and "55.5" in SOL


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True,
                          cwd=EXERCISES, check=True).stdout


@pytest.mark.reference
def test_exercise_4_reference():
    out = run("ex4_breakpoints.py")
    assert "system prompt only   found  29.5%  written  0.03%  bill  73.5%" in out
    assert "every message        found  60.4%  written 38.58%  bill  55.3%" in out
    assert "29.5\\,\\% & 0.03\\,\\% & 73.5\\,\\%" in SOL and "60.4\\,\\% & 38.58\\,\\% & 55.3\\,\\%" in SOL


@pytest.mark.reference
def test_exercise_5_reference():
    rows = [line.split() for line in run("ex5_tenants.py").splitlines()[1:]]
    for n, shared, salted, lost in rows:
        assert f"{n} & {shared[:-1]}\\,\\% & {salted[:-1]}\\,\\% & {lost[:-1]}\\,\\%" in SOL


@pytest.mark.reference
def test_exercise_6_reference():
    for line in run("ex6_ttl_lru.py").splitlines()[1:]:
        ttl, found, mean, peak, lru_mean, lru_peak = line.split()
        cells = [ttl, f"{found[:-1]}\\,\\%", mean.replace(",", "\\,"), peak.replace(",", "\\,"),
                 f"{lru_mean[:-1]}\\,\\%", f"{lru_peak[:-1]}\\,\\%"]
        assert " & ".join(cells) in SOL


@pytest.mark.reference
def test_exercise_7_reference():
    for line in run("ex7_routing.py").splitlines()[1:]:
        n, *name, found, ratio = line.split()
        assert f"{n} & {' '.join(name)} & {found[:-1]}\\,\\% & {ratio}" in SOL


@pytest.mark.reference
def test_problem_reference():
    out = run("pb_breakeven.py")
    for text in ("52,925 writes", "51.1% of", "mean 1.57 reuses", "21.0% of", "= 21.7%", "= 52.6%",
                 "chat                    hit rate  60.4%  bill  55.3%", "agent                   hit rate  61.2%  bill  82.9%",
                 "chat, 1 turn, 1 system  hit rate  33.9%  bill 132.9%", "chat, 1 turn, 1 system  hit rate  33.9%  bill  85.3%"):
        assert text in out, text
    for text in ("52\\,925 writes", "51.1\\,\\%", "1.57 reuses", "21.0\\,\\%", "21.7\\,\\%", "52.6\\,\\%",
                 "chat & 60.4\\,\\% & 55.3\\,\\% & 84.2\\,\\%", "agent & 61.2\\,\\% & 54.4\\,\\% & 82.9\\,\\%",
                 "chat, 1 turn, 1 system & 33.9\\,\\% & 85.3\\,\\% & 132.9\\,\\%"):
        assert text in SOL, text
