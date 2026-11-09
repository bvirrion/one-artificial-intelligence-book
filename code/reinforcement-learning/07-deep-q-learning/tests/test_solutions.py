"""The numbers the solutions quote, recomputed by their scripts."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EXERCISES = HERE / "exercises"


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True, env=env).stdout


def test_ceiling():
    out = run("ceiling.py")
    for x in ("99.34", "393.62", "0.9227"):
        assert x in out


def test_boxes():
    out = run("boxes.py")
    for x in ("20000", "0.750", "0.148", "1620000"):
        assert x in out


def test_pace():
    out = run("pace.py")
    for x in ("68 refreshes", "229 refreshes", "114500 moves", "458 refreshes", "26.77"):
        assert x in out


def test_triad_gamma():
    out = run("triad_gamma.py")
    for x in ("0.01759", "1.491", "52.48", "1.32e+08"):
        assert x in out


def test_draws():
    out = run("draws.py")
    for x in ("expected 175.13, drawn 188", "expected  86.69, drawn 73", "mean per move 31.87"):
        assert x in out


def test_huber_weight():
    out = run("huber_weight.py")
    for x in ("squared 0.425, Huber 0.034", "squared 0.198", "squared 0.385, Huber 0.172"):
        assert x in out


def test_catch_exact():
    out = run("catch_exact.py")
    for x in ("0.9227 0.9227", "-0.5560 -0.5528 -0.5508", "random -0.5536"):
        assert x in out


def test_broadcast():
    out = run("broadcast.py")
    for x in ("(8, 8)", "the slip 2.2119, the identity 2.2119, the right loss 1.7010", "3.2317", "3.5925"):
        assert x in out


def test_weekend():
    out = run("weekend.py")
    for x in ("75.76", "88.48", "8.65", "19.03", "70.36", "90.05"):
        assert x in out


@pytest.mark.reference
def test_logbook():
    out = run("logbook.py")
    for x in (" 9000    13.0        75.9         103.6", "12000     9.0        98.7         154.5",
              "mask back        119         90.0    280         76.7    500        100.1"):
        assert x in out
