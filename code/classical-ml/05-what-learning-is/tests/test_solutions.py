"""Every numerical answer in the solutions file, recomputed."""
import importlib.util
import math
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EX = HERE / "exercises"
sys.path.insert(0, str(EX))
sys.path.insert(0, str(HERE / "steps"))
ROOT = HERE.parents[2]
SOL = (ROOT / "parts/classical-ml/solutions/05-what-learning-is.tex").read_text(encoding="utf8")
# Term links unwrapped: the prose as the reader sees it.
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)


def load(name):
    spec = importlib.util.spec_from_file_location(name, EX / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_monotone():
    steps, train, test = load("monotone").main()
    assert (steps, train, test) == (2000, 0, 1133)
    assert "1\\,133 times" in SOL


def test_duplicates():
    floor, reached = load("duplicates").main()
    assert f"{floor:.4f}" == "0.0205"
    assert abs(floor - reached) < 1e-12


def test_floor():
    rows = dict(load("floor").main())
    assert f"{rows['degree 3']:.4f}" == "0.0669"
    assert f"{rows['degree 3'] - rows['degree 5']:.4f}" == "0.0043"


def test_size():
    rows = load("spread").main()
    assert [f"{s:.4f}" for _, _, s in rows] == ["0.0330", "0.0100", "0.0032", "0.0010"]


@pytest.mark.reference
def test_cut():
    rows = load("cut").main()
    assert [f"{r[1]:.4f}" for r in rows] == ["0.2642", "0.0776", "0.0790", "0.0823", "0.0894", "0.1376"]
    assert [f"{r[2]:.4f}" for r in rows] == ["0.2862", "0.1099", "0.0933", "0.0849", "0.0872", "0.1120"]
    assert f"{rows[0][3]:.2f}" == "2.78"
    assert f"{rows[-1][3]:.2f}" == "6.51"
    assert f"{rows[-1][4]:.2f}" == "0.27"
    assert f"{rows[1][4]:.2f}" == "0.00"


def test_cut_small():
    rows = load("cut").main(datasets=20)
    assert rows[-1][3] > rows[1][3]


def test_optimism_small():
    rows = load("optimism").main(datasets=60)
    assert rows[0][1] < rows[2][1]


def test_groups():
    a, b = load("groups").main()
    assert f"{a:.4f}" == "0.0473"
    assert f"{b:.4f}" == "1.0579"


def test_fortune_formula_above_table():
    f = load("fortune")
    assert f"{f.exceed(65, 100):.6f}" == "0.001759"
    assert round(1 / f.exceed(65, 100)) == 569
    assert f"{f.formula(10000, 100):.4f}" == "0.2146"
    assert f"{f.formula(20000, 100):.4f}" == "0.2225"
    assert round(math.log(10000) / (2 * 0.01**2)) == 46052


def test_fortune_table_small():
    import numpy as np

    f = load("fortune")
    rng = np.random.default_rng(0)
    inflation = f.best_of(100, 100, rng, repeats=200) - 0.5
    assert 0.1 < inflation < f.formula(100, 100)


def test_interview_arithmetic():
    assert f"{math.sqrt(0.16 / 1000):.4f}" == "0.0126"
    assert f"{math.sqrt(2 * math.log(200)):.2f}" == "3.26"
    assert f"{math.sqrt(0.09 / 1000):.4f}" == "0.0095"
    assert f"{math.sqrt(2 * math.log(1000)):.2f}" == "3.72"
    assert f"{math.sqrt(0.09 / 2000):.4f}" == "0.0067"
