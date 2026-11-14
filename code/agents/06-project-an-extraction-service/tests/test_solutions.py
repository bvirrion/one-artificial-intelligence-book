"""Every number in chapter 6's solutions: the arithmetic is recomputed, ex1 (regular expressions
only) runs as a fast test, and every script that needs EXTRACTOR, a cached run of 19 minutes per
configuration, is a reference test."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/agents/solutions/06-project-an-extraction-service.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True,
                          text=True, cwd=EXERCISES, check=True).stdout


def test_arithmetic():
    assert 1 - 1 / 20 == 0.95 and 1 - 1 / 40 == 0.975 and "$q \\ge 0.975$" in SOL
    assert round(0.999 ** 50, 2) == 0.95 and "the product is about 0.95" in SOL
    assert 50 * 2 == 100 and "100 minutes" in SOL
    assert round(91 / 200, 3) == 0.455 and round(19 / 500, 3) == 0.038
    assert round(3980 * 2 / 60) == 133 and round(0.0066 * 6020) == 40
    assert 4 == (1 / 0.5) ** 2 and math.isclose(1 - 0.06 / 2 * 2, 0.94)


def test_ex1():
    out = run("ex1_pieces.py")
    assert "pieces wrong on dev: 126, families ['label', 'table']" in out
    assert "dev: pieces 0.996, mean 0.986" in out and "test: pieces 0.838, mean 0.851" in out
    assert "126 dev documents with pieces wrong, 124 are labels" in SOL and "0.986" in SOL


@pytest.mark.reference
def test_model_exercises():
    out = run("ex2_families.py")
    for line in ("invoice           0.050 [0.031, 0.069]        0.950 [0.910, 0.990]",
                 "chat              0.000 [0.000, 0.000]        0.869 [0.798, 0.939]",
                 "letter            0.981 [0.958, 1.005]        0.960 [0.921, 0.999]",
                 "email             0.956 [0.913, 0.998]        0.954 [0.911, 0.997]"):
        assert line in out, line
    out = run("ex3_cut.py")
    assert "cut to the first 227 characters: fields right [0, 0, 0, 0, 0, 0]" in out
    assert "'2020202020202020', log p -0.1351" in out and "[6, 4, 4, 3, 3, 5]" in out
    out = run("ex4_repair.py")
    for n, share in ((12, "0.115"), (15, "0.100"), (22, "0.108")):
        assert f"'repaired': {n}" in out and share in out
    assert "'invalid': 147" in out
    out = run("ex5_margin.py")
    assert "margin 0.005: C1 yes, C2 no, C3 no; field-level accuracy 0.963" in out
    assert "margin 0.010: C1 yes, C2 no, C3 yes; field-level accuracy 0.960" in out
    assert "reverse order, margin 0.010: C3 no, C2 no, C1 yes; field-level accuracy 0.963" in out
    out = run("ex6_slices.py")
    assert "C1 on seen families: 0.001 [-0.015, 0.018]  n 197  rejected" in out
    assert "C3 on new  families: -0.008 [-0.028, 0.011]  n 103  rejected" in out
    out = run("ex7_confidence.py")
    assert "the  50 least sure: 21 wrong" in out and "the 100 least sure: 24 wrong" in out
    assert out.strip().endswith("67, 186]")
    out = run("ex8_next_family.py")
    assert "shipped: 109 of 200 returned, 109 of them with a wrong field" in out
    assert "shipped  shipm 0.00 origi 0.06 desti 0.21 date 0.01" in out


@pytest.mark.reference
def test_problem():
    out = run("pb_backlog.py")
    for text in ("product 0.546; all eight right 0.827 [0.804, 0.850]; refused 56",
                 "lowest threshold with at most 1 % error: 0.727, coverage 0.606",
                 "Chow threshold 0.775; on the other 500: coverage 0.602, error 0.0066, "
                 "cost 0.478 (review all 1.0, review none 2.444)",
                 "coverage bootstrap 95 % interval [0.560, 0.646]",
                 "cost bootstrap 95 % interval [0.380, 0.602]",
                 "6020 skip review; 133 hours of review; 40 wrong records unreviewed",
                 "threshold 0.850, coverage 0.476"):
        assert text in out, text
    assert "0.602 skip review, with 0.66\\,\\% of them wrong" in SOL
