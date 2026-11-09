"""Every number in chapter 17's solutions that does not depend on the machine, recomputed; the reference tests run
the exact exercise scripts and check what they print. ex7, ex8 run engines and are measured: their solutions are
checked against the run recorded in the chapter's brief."""
import math
import subprocess
import sys
from pathlib import Path
from statistics import NormalDist

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/inference/solutions/17-deploying-a-model.tex").read_text(encoding="utf8").split())
RUNS = (ROOT / "sources/inference/17-deploying-a-model.md").read_text(encoding="utf8")


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True, cwd=EXERCISES,
                          check=True).stdout


def test_exercise_2_arithmetic():
    assert math.floor(8 * 0.25) == 2 and math.ceil(8 * 0.25) == 2 and 8 + 2 == 10 and 8 - 2 == 6
    assert "at most 2 unavailable and at most 10 Pods" in SOL and "about 10 minutes" in SOL


def test_exercise_5_formula():
    z = NormalDist().inv_cdf(0.95) + NormalDist().inv_cdf(0.9)
    need = [z**2 * b * (1 - b) / (0.8 - b) ** 2 for b in (0.8 * 0.98, 0.8 * 0.95, 0.8 * 0.9, 0.8 * 0.8)]
    assert [round(n) for n in need] == [5665, 976, 270, 77] and "5\\,665" in SOL
    assert round(5665 / 0.05 / 3600, 1) == 31.5 and "31.5 hours" in SOL


def test_problem_arithmetic():
    z = NormalDist().inv_cdf(0.99) + NormalDist().inv_cdf(0.9)
    need = z**2 * 0.76 * 0.24 / 0.04**2
    assert round(need) == 1484 and "1\\,484" in SOL
    assert round(need * 0.04) == 59 and round(0.04 / 0.08, 1) == 0.5


@pytest.mark.reference
def test_exercise_1_reference():
    out = run("ex1_manifest.py")
    assert "differ: version, tier, weights, config, probe" in out and "the same: tokenizer, engine, sampler" in out


@pytest.mark.reference
def test_exercise_3_reference():
    out = run("ex3_probe_blind.py")
    rows = [line.split() for line in out.splitlines()[1:]]
    assert len(rows) == 16 and all(r[4] == "yes" for r in rows)
    assert sum(r[5] == "no" for r in rows) == 8 and sum(r[3] == "yes" and r[5] == "no" for r in rows) == 3
    assert "8 of the 16" in SOL and "3 of them" in SOL


@pytest.mark.reference
def test_exercise_4_reference():
    out = run("ex4_peeking.py")
    assert "alarms at the end of 6 hours 4.9%; at any of 36 looks 25.8%" in out and "25.8\\,\\%" in SOL


@pytest.mark.reference
def test_exercise_5_reference():
    out = run("ex5_needed.py")
    assert "976          5.4 h             3.3 min" in out


@pytest.mark.reference
def test_exercise_6_reference():
    out = run("ex6_pinned.py")
    assert "41 sessions open at the switch;  75 later turns on v1; v1 needed   197 s" in out
    assert "172 sessions open at the switch; 315 later turns on v1; v1 needed  1228 s" in out
    assert "197\\,s" in SOL and "1\\,228\\,s" in SOL


@pytest.mark.reference
def test_problem_reference():
    out = run("pb_plan.py")
    assert "Part I: the canary requests needed, control unlimited: 1,484" in out
    assert "5%            1,552    25.9 min        62" in out and "50%            2,786     4.6 min       111" in out
    assert "detects the drop 92.3%, alarms on itself 1.12%" in out
    assert "the same plan takes 86.2 min; a 25 % canary at night 21.3 min" in out


def test_measured_solutions_match_the_recorded_runs():
    assert "484 requests: lost 0; served by v1 175, by v2 309; four engines held for 2.5 s" in RUNS
    assert "lost nothing" in SOL and "2.5 seconds" in SOL
    assert "no request to the canary 0.13 s after it began" in RUNS and "requests the broken canary answered: 1" in RUNS
    assert "rolled back 2.6 s after the canary began" in RUNS and "2.6 seconds" in SOL
