"""Every numerical answer in the solutions file, recomputed: arithmetic here, runs as `reference`."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)],
                          capture_output=True, text=True, check=True, cwd=HERE / "exercises").stdout


def chi2(c):
    m = sum(c) / len(c)
    return sum((x - m) ** 2 / m for x in c)


def test_arithmetic():
    betas = [1e-4 + (0.02 - 1e-4) * (j - 1) / 999 for j in range(1, 501)]
    s1, s2 = sum(betas), sum(b * b for b in betas)
    assert round(s1, 4) == 2.5350 and round(math.exp(-s1), 4) == 0.0793
    assert round(s2, 4) == 0.0170 and round(math.exp(-s1 - s2 / 2), 4) == 0.0786
    assert round(2.011 / 4, 3) == 0.503 and round(2.011 * 0.5241 * (1 - 0.5241), 3) == 0.502
    assert round(1.539 - 1.036, 3) == 0.503
    assert round(math.sqrt(0.8 * 0.2 / 4000), 3) == 0.006
    assert round(math.sqrt(0.396), 3) == 0.629 and round(0.396 * 2.011 + 0.604, 2) == 1.40
    assert round(0.902 - 0.891, 3) == 0.011 and round(0.902 - 0.896, 3) == 0.006
    bands = [(10, 1.915), (90, 0.814), (150, 1.027), (250, 0.730), (500, 0.059)]
    total = sum(n * v for n, v in bands) / 1000
    assert round(total, 3) == 0.458
    assert [round(100 * n * v / 1000 / total, 1) for n, v in bands] == [4.2, 16.0, 33.6, 39.8, 6.4]
    assert round(100 * (150 * 1.027 + 250 * 0.730) / 1000 / total) == 73
    assert round(chi2([209, 276, 272, 344, 307, 179, 171, 236])) == 106
    assert round(chi2([474, 394, 438, 419, 440, 379, 389, 420]), 1) == 16.6
    assert round(chi2([439, 413, 434, 597, 435, 398, 439, 452]), 1) == 58.6
    pooled3, total_pooled = 502 + 584 + 547 + 552 + 596, 18017
    assert pooled3 == 2781 and round(pooled3 / total_pooled, 3) == 0.154


def test_problem_pooled_total():
    rows = [[449, 442, 474, 502, 468, 363, 461, 436], [433, 419, 393, 584, 466, 409, 476, 439],
            [441, 394, 425, 547, 493, 423, 430, 422], [411, 422, 441, 552, 479, 429, 449, 432],
            [426, 434, 403, 596, 442, 428, 437, 447]]
    assert sum(map(sum, rows)) == 18017
    assert [round(chi2(r), 1) for r in rows] == [25.7, 55.6, 37.9, 31.8, 55.5]


@pytest.mark.reference
def test_fast_exercises():
    text = run("ratio.py")
    assert "step    2: r_k 0.4547, variance term (r - 1 - ln r) 0.2428" in text
    assert "step   10: r_k 0.8528, variance term (r - 1 - ln r) 0.0120" in text
    assert "step  100: r_k 0.9819, variance term (r - 1 - ln r) 0.0002" in text


@pytest.mark.reference
def test_sampling_exercises():
    text = run("posterior_var.py")
    assert "beta     : 8 of 8 modes, on a cluster 0.902" in text
    assert "posterior: 8 of 8 modes, on a cluster 0.910, counts 444 411 443 602 436 405 441 457" in text
    text = run("late_start.py")
    assert "start at  500: 8 of 8 modes, on a cluster 0.891" in text
    assert "start at  300: 8 of 8 modes, on a cluster 0.896" in text and "mean radius 2.002" in text
    text = run("weights_seeds.py")
    assert "diffusion seed 2: counts 433 419 393 584 466 409 476 439, chi2  55.6" in text
    assert "true      seed 5: counts 498 472 497 546 512 495 473 456, chi2  11.0" in text


@pytest.mark.reference
def test_training_exercises():
    assert "share on the heavy cluster: 0.795 (truth 0.800); true samples 0.806" in run("two_modes.py")
    text = run("bound_weights.py")
    assert "weight of step 1 over step 1000: 26.7" in text
    assert "bound-weighted: 8 of 8 modes, on a cluster 0.498" in text
    text = run("hundred_steps.py")
    assert "alpha_bar at T: 2.04e-05" in text and "T = 100: 8 of 8 modes, on a cluster 0.838" in text
