"""Every numerical answer in the solutions file, recomputed: arithmetic here, runs as `reference`."""
import math
import subprocess
import sys
from pathlib import Path

import pytest
from scipy import stats

HERE = Path(__file__).resolve().parents[1]


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)],
                          capture_output=True, text=True, check=True, cwd=HERE / "exercises").stdout


def test_arithmetic():
    assert [round(1 - math.exp(-r ** 2 / 2), 4) for r in (1, 2, 3, 4)] == [0.3935, 0.8647,
                                                                          0.9889, 0.9997]
    assert round(math.sqrt(2 * math.log(10)), 3) == 2.146
    assert [round(2 / 2 ** n, 4) for n in (3, 4, 5, 6, 7, 8, 9)] == [0.25, 0.125, 0.0625, 0.0312,
                                                                    0.0156, 0.0078, 0.0039]
    assert 2 / 2 ** 8 > 0.05 / 7 > 2 / 2 ** 9 and round(0.05 / 7, 4) == 0.0071
    assert round(stats.beta.ppf(0.025, 1, 10), 3) == 0.003
    assert round(stats.beta.ppf(0.975, 2, 9), 2) == 0.45
    d = [2, 9, 4, 5, 5]
    sd = math.sqrt(sum((x - 5) ** 2 for x in d) / 4)
    assert round(sd, 2) == 2.55
    assert round(stats.norm.ppf(1 - 0.05 / 14), 2) == 2.69
    assert math.ceil(((1.96 + 0.8416) * sd) ** 2) == 52


def test_fast_exercises():
    text = run("seeds_needed.py")
    assert " 6 seeds: smallest p 0.0312; below 0.05: True; below 0.05/7: False" in text
    assert " 9 seeds: smallest p 0.0039; below 0.05: True; below 0.05/7: True" in text


@pytest.mark.reference
def test_audit_exercises():
    text = run("radius.py")
    assert "radius 2.000 sd: modes 25, quality 0.8604, formula 0.8647" in text
    assert "radius 2.146 sd: modes 25, quality 0.8965, formula 0.9000" in text
    text = run("stray.py")
    assert "stray share 0.30: quarter rule  6, one-sample rule 23, quality 0.711" in text
    assert "stray share 0.10: quarter rule  6, one-sample rule 12, quality 0.894" in text
    text = run("pb_seeds.py")
    assert "R1, 0.1            gains  +2  +9  +4  +5  +5  mean  +5.0  sd  2.55" in text
    assert "R1: seeds for a gain of 1 at alpha 0.0071: 82" in text
    assert "R1: seeds for a gain of 5 at alpha 0.0500: 3" in text


@pytest.mark.reference
def test_image_exercises():
    text = run("template_noise.py")
    assert "noise 0.10: classes 10, sure 0.939, spread from 0.21 to 0.54" in text
    assert "noise 0.50: classes  4, sure 0.423, spread from 0.55 to 0.85" in text
    text = run("image_mbstd.py")
    assert "minibatch std: classes 2, sure 0.203, per class [0, 0, 0, 2, 0, 39, 264, 0, 101, 0]" in text


@pytest.mark.reference
def test_training_exercises():
    text = run("low_quality.py")
    assert "R1, 0.1  share at distance 0-0.15, 0.15-0.3, 0.3-0.5, beyond: 0.302 0.269 0.355 0.074" in text
    text = run("slow_rate.py")
    assert "seed 0, 24000 steps:  9 modes, quality 0.798" in text
    assert "seed 1, 24000 steps:  8 modes, quality 0.727" in text
    text = run("fresh_seeds.py")
    assert "seeds 5-9: 25/0.914 25/0.935 25/0.912 25/0.936 25/0.932 -> passes: True" in text
