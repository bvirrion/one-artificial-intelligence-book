"""Every numerical answer in the solutions file, recomputed; exact digits of training runs carry the reference marker."""
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/distributed/solutions/14-project-a-fault-tolerant-trainer.tex").read_text(encoding="utf8").split())
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}
C, M = 10, 500


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True, env=ENV, timeout=400).stdout


def exact(T, C=C, M=M, R=0):
    return (M + R) * (math.exp((T + C) / M) - 1) / T - 1


def simulate(interval, seed, work=100_000):
    rng = random.Random(seed)
    clock, done, next_failure = 0, 0, rng.expovariate(1 / M)
    while done < work:
        segment = min(interval, work - done)
        if clock + segment + C > next_failure:
            clock = next_failure
            next_failure = clock + rng.expovariate(1 / M)
            continue
        clock += segment + C
        done += segment
    return clock / work - 1


def resume_step(kill, every):
    """The kills happen before step `kill`, so the last save is the largest multiple of `every` not above it."""
    return kill // every * every


def test_exercise_1_interval_50():
    assert resume_step(250, 50) == 250 and resume_step(450, 50) == 450 and resume_step(510, 50) == 500
    redone = (250 - resume_step(250, 50)) + (450 - resume_step(450, 50)) + (510 - resume_step(510, 50)) + 50
    assert redone == 60 and "That is 60 steps in all" in SOL
    assert 250 + 250 + 110 + 100 + 100 == 810 and round(100 * 210 / 600) == 35


def test_exercise_6():
    m = 60 * 24 / 105
    assert round(m, 1) == 13.7
    assert round(math.sqrt(2 * m / 6), 1) == 2.1 and round(100 * math.sqrt(2 / 6 / m), 1) == 15.6
    assert round(math.sqrt(2 * m / 60), 2) == 0.68 and round(100 * math.sqrt(2 / 60 / m), 1) == 4.9


def test_problem_part_1_and_2():
    assert math.sqrt(2 * C * M) == pytest.approx(100) and C / 100 + 100 / (2 * M) == pytest.approx(0.2)
    assert round(100 * (0.227 - 0.2) / 0.227) == 12
    assert round(exact(100), 3) == 0.230 and round(exact(1000), 3) == 2.269
    L = 110
    terms = [C / M, C * C / (2 * M * 100), L**3 / (6 * M * M * 100)]
    assert [round(t, 4) for t in terms] == [0.02, 0.001, 0.0089]
    assert round(0.2 + sum(terms), 4) == 0.2299
    best = min(range(1, 1000), key=exact)
    assert best == 93 and round(exact(93), 4) == 0.2299 and round(exact(100), 4) == 0.2304
    assert round(100 * (exact(100) - exact(93)), 2) == 0.05


def test_problem_part_3():
    for R in (0, 20, 500):
        assert min(range(1, 1000), key=lambda T: exact(T, R=R)) == 93
    assert round(exact(93, R=20), 3) == 0.279 and round(100 * (exact(93, R=20) - exact(93)), 1) == 4.9


def test_exact_expected_time_by_simulation():
    """E = M(exp(L/M) - 1), checked directly, without the formula's help."""
    rng = random.Random(1)
    L, total, runs = 110, 0.0, 200_000
    for _ in range(runs):
        while (t := rng.expovariate(1 / M)) < L:
            total += t
        total += L
    assert total / runs == pytest.approx(M * (math.exp(L / M) - 1), rel=0.01)


@pytest.mark.parametrize("N,mean,young,first,at_young", [(100, 438.3, 12.09, 0.028, 0.028), (1000, 43.83, 3.82, 0.087, 0.093),
                                                        (10_000, 4.38, 1.21, 0.276, 0.337)])
def test_problem_part_4(N, mean, young, first, at_young):
    m, cost = 5 * 365.25 * 24, 1 / 6
    assert m == 43_830
    mt = m / N
    t = math.sqrt(2 * cost * mt)
    assert round(mt, 2) == pytest.approx(mean, abs=0.01) and round(t, 2) == young
    assert round(math.sqrt(2 * cost / mt), 3) == first and round(exact(t, cost, mt), 3) == at_young


def test_problem_part_4_breakdown():
    m, cost, mt = 43_830, 1 / 6, 43_830 / 100_000
    t = math.sqrt(2 * cost * mt)
    assert round(math.sqrt(2 * cost / mt), 3) == 0.872 and round(exact(t, cost, mt), 3) == 1.865
    best = min((x / 1000 for x in range(10, 5000)), key=lambda T: exact(T, cost, mt))
    assert round(best, 2) == 0.28 and round(exact(best, cost, mt), 3) == 1.772
    assert math.sqrt(2 * cost * 100 / m) * 10 == pytest.approx(math.sqrt(2 * cost * 10_000 / m))


def test_interview_question_3():
    assert round(math.sqrt(2 * 5 * 240)) == 49 and round(100 * math.sqrt(2 * 5 / 240)) == 20


@pytest.mark.reference
def test_problem_question_10_more_runs():
    values = [simulate(1000, s) for s in range(400)]
    mean = sum(values) / 400
    se = math.sqrt(sum((v - mean) ** 2 for v in values) / 399 / 400)
    assert round(mean, 3) == 2.272 and round(se, 3) == 0.012
    few = [simulate(1000, s) for s in range(20)]
    mean20 = sum(few) / 20
    se20 = math.sqrt(sum((v - mean20) ** 2 for v in few) / 19 / 20)
    assert round(se20, 2) == 0.06 and round(mean20, 3) == 2.209


@pytest.mark.reference
def test_exercises_3_and_4_digits():
    printed = run("resume_variants.py")
    lines = {line[:21].strip(): line for line in printed.splitlines()}
    assert "val 4.149" in lines["unbroken"] and "identical True" in lines["everything"]
    for name, value in (("no optimiser", "4.190"), ("no generator", "4.159"), ("neither", "4.200"), ("step off by one", "4.147")):
        assert f"val {value}" in lines[name] and "identical False" in lines[name]
        assert value in SOL


@pytest.mark.reference
def test_exercise_5_digits():
    printed = run("elastic.py")
    assert "2 workers to step 600: val 4.149  weights 8ab0ff431799" in printed and "8ab0ff431799" in SOL


@pytest.mark.reference
def test_exercise_7_digits():
    lines = run("per_rank.py").splitlines()
    assert lines[1] == "val 5.117  weights 10517a73df30"
    assert lines[3] == "val 5.118  weights e3e2c7a43c12"
    assert lines[5] == "val 5.117  weights 10517a73df30"


@pytest.mark.reference
def test_exercise_8_never_advances():
    printed = run("short_timeout.py")
    assert printed.count("a worker gave up") == 10
    assert "resumed" not in printed and "val " not in printed


@pytest.mark.reference
def test_outside_kills_keep_the_bits():
    lines = run("random_kills.py").splitlines()
    assert len(lines) == 4
    assert all("identical True" in line for line in lines)
    # Kills come on a timer, so a fast run can finish before the third one. Each seed must still have been interrupted.
    assert all(int(line.split()[2]) >= 1 for line in lines)
