"""Every numerical answer in the solutions file, recomputed. Scripts that read the cached runs are `reference`."""
import csv
import math
import os
import random
import re
import statistics
import subprocess
import sys
from pathlib import Path

import pytest
from lab.corpus import DATA

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOLUTIONS = " ".join((ROOT / "parts/language-models/solutions/15-choosing-hyperparameters.tex")
                     .read_text(encoding="utf8").split())
SOLUTIONS = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOLUTIONS)  # term links off
ROWS = {r["model"]: r for r in csv.DictReader(open(DATA / "published_configs.csv", encoding="utf8"))}


def script(name):
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, str(HERE / "exercises" / name)], capture_output=True, text=True, check=True,
                          env=env).stdout


def shape():
    namespace = {}
    exec((HERE / "steps" / "s11_recipe.py").read_text(encoding="utf8").split("rows = ")[0], namespace)
    return namespace["shape"]


def test_table_answers():
    aspect = [int(r["d"]) / int(r["layers"]) for r in ROWS.values()]
    assert round(min(aspect)) == 33 and round(max(aspect)) == 205 and round(statistics.median(aspect)) == 106
    assert 128 / 4 == 32 and 128 // 4 == 32
    assert 12 * 96 * 12_288**2 == 173_946_175_488 and round(173_946_175_488 / 175e9, 3) == 0.994
    assert 12 * 6 * 512**2 == 18_874_368 and round(18_915_328 / 18_874_368 - 1, 3) == 0.002
    assert round(35 * 4**1.28) == 206 and round(35 * 2**1.28) == 85
    assert round(128 / 206, 2) == 0.62 and round(64 / 85, 2) == 0.75
    for number in ("173\\,946\\,175\\,488", "99.4\\,\\%", "206", "0.62", "0.75"):
        assert number in SOLUTIONS, number


def test_recipe_answers():
    f = shape()
    assert f(25_000_000, 64) == (8, 512, 8) and 12 * 8 * 512**2 == 25_165_824
    assert f(50_000_000, 128) == (10, 640, 5) and 12 * 10 * 640**2 == 49_152_000
    assert round((50e6 / (12 * 35**2)) ** (1 / 3.56), 1) == 9.8 and round(math.sqrt(50e6 / 120)) == 645
    assert round(12 * 35**2) == 14_700
    published = {"Pythia 410M": 24, "OPT-1.3B": 24, "GPT-3 6.7B": 32, "LLaMA 13.0B": 40, "Chinchilla 70B": 80}
    off = {}
    for name, layers in published.items():
        r = ROWS[name]
        off[name] = round(100 * abs(f(12 * layers * int(r["d"]) ** 2)[0] / layers - 1))
    assert list(off.values()) == [33, 0, 19, 15, 9]
    for number in ("25\\,165\\,824", "49\\,152\\,000", "14\\,700", "33, 0, 19, 15 and 9"):
        assert number in SOLUTIONS, number


def test_vocabulary_steps():
    assert round(1500 * 1.987 / 2.423) == 1230 and round(1500 * 1.987 / 2.812) == 1060


def test_expected_maxima():
    rng = random.Random(0)
    best_of = {k: statistics.mean(max(rng.gauss(0, 1) for _ in range(k)) for _ in range(40_000)) for k in (3, 8, 20)}
    assert abs(best_of[3] - 0.85) < 0.02 and abs(best_of[8] - 1.42) < 0.02 and abs(best_of[20] - 1.87) < 0.02
    assert round(0.010 / 1.69, 3) == 0.006 and round(0.021 / 1.69, 3) == 0.012
    assert round(1.42 * 0.006, 3) == 0.009 or round(1.42 * 0.0059, 3) == 0.008
    assert round(statistics.mean([0.0049, 0.0109, 0.0035]), 4) == 0.0064
    assert round(statistics.mean([-0.0025, -0.0015, 0.0022]), 4) == -0.0006


@pytest.mark.reference
def test_equal_total_answer():
    out = script("equal_total.py")
    for line in (" 80   1         77,680         167,280   3.234  3.218  3.234   3.228",
                 " 64   2         99,584         171,264   3.345  3.336  3.327   3.336",
                 " 48   4        112,416         166,176   3.498  3.477  3.484   3.487"):
        assert line in out, line
    assert round(3.336 - 3.228, 3) == 0.108 and round(3.487 - 3.336, 3) == 0.151 and round(3.487 - 3.228, 3) == 0.259


@pytest.mark.reference
def test_long_answer():
    out = script("long.py")
    for line in (" 96   1                      3.164                         2.781",
                 " 64   2                      3.345                         2.881",
                 " 48   4                      3.498                         2.969"):
        assert line in out, line
    assert (round(2.881 - 2.781, 3), round(2.969 - 2.881, 3)) == (0.100, 0.088)
