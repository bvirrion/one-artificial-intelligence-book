"""Every numerical answer in the solutions file, recomputed. Scripts that load the cached base model are `reference`."""
import csv
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from lab.accounting import flops, parameters
from lab.base_model import BASE

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOLUTIONS = " ".join((ROOT / "parts/language-models/solutions/13-project-gpt-from-scratch.tex")
                     .read_text(encoding="utf8").split())
SOLUTIONS = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOLUTIONS)  # term links off


def script(name):
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, str(HERE / "exercises" / name)], capture_output=True, text=True, check=True,
                          env=env).stdout


def test_arithmetic():
    assert 5_000 * 16 * 64 == 5_120_000 and round(5_120_000 / 3_710_719, 2) == 1.38
    assert 11_000 * 8 * 128 == 11_264_000 and round(11_264_000 / 3_710_719, 2) == 3.04
    assert math.ceil(5 * 3_710_719 / 1024) == 18_119
    perplexities = {k: round(math.exp(v), 1) for k, v in [("uniform", 6.269), ("unigram", 5.289), ("bigram", 3.641),
                    ("3-gram", 2.904), ("small", 2.924), ("backoff", 2.566), ("base", 2.518)]}
    assert perplexities == {"uniform": 527.9, "unigram": 198.1, "bigram": 38.1, "3-gram": 18.2, "small": 18.6,
                            "backoff": 13.0, "base": 12.4}
    assert round(math.exp(-0.048), 3) == 0.953
    assert round((2 * 0.0031 / 0.01) ** 2, 2) == 0.38 and math.ceil((2 * 0.031 / 0.01) ** 2) == 39
    assert 786_432 + 1_222 * 128 == parameters(BASE)["total"] == 942_848
    step = flops(BASE, 128, 8)["total"]
    assert step == 2_040_004_608 and round(3 * step * 11_000 / 1e13, 1) == 6.7
    assert round(11_000 * step / 18e9) == 1_247 and round(11_000 * step / 18e9 / 60, 1) == 20.8
    assert round(60_388_356 / 2**20, 1) == 57.6 and round(2.924 - 2.518, 3) == 0.406
    for number in ("18\\,119", "12.4", "0.953", "39 runs", "6.7 \\times 10^{13}", "20.8 minutes", "0.406"):
        assert number in SOLUTIONS, number


def test_curve_numbers():
    rows = {int(r["step"]): float(r["val"]) for r in
            csv.DictReader(open(ROOT / "figdata/language-models/13-project-gpt-from-scratch/curve.csv"))}
    assert rows[9000] == 2.5373 and rows[11000] == 2.5144 and round(rows[9000] - rows[11000], 3) == 0.023
    assert round(rows[7000] - rows[9000], 3) == 0.081
    assert rows[8000] > 2.566 > rows[8500]


@pytest.mark.reference
def test_eighth_bug():
    out = script("eighth_bug.py")
    assert "targets 1 ahead: 2.3525; training loss on the same windows 2.3525; test passes" in out
    assert "targets 2 ahead: 8.7377; training loss on the same windows 2.3525; test FAILS" in out


@pytest.mark.reference
def test_domain_ladder():
    out = script("domain_ladder.py")
    for row in ("math          2.388   2.302      0.086", "earth         2.610   2.592      0.018",
                "biology       2.852   2.820      0.032"):
        assert row in out


@pytest.mark.reference
def test_mixture():
    out = script("mixture.py")
    assert "base           2.5175 nats per token on 405,500 tokens" in out
    assert "half and half  2.4265" in out and "weight 0.6 on the model: 2.4250" in out
    assert round(2.5175 - 2.4265, 3) == 0.091


@pytest.mark.reference
def test_listed_blocks():
    out = script("listed_blocks.py")
    assert "GPT          942,848 parameters trained; val 3.650" in out
    assert "ListedBlocks 151,808 parameters trained; val 3.760" in out
