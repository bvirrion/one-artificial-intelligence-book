"""Every numerical answer in the solutions file, recomputed."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EX = HERE / "exercises"
sys.path.insert(0, str(EX))
sys.path.insert(0, str(HERE / "steps"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, EX / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def test_left_out():
    rows, limit = load("left_out").main()
    assert [round(r[1], 4) for r in rows] == [0.25, 0.3487, 0.366, 0.3679] and round(limit, 4) == 0.3679


def test_how_many():
    assert load("how_many").main() == {0.02: 490, 0.1: 90, 0.3: 24, 0.7: 5}


def test_never_out():
    rows = load("never_out").main()
    assert [round(r[1], 3) for r in rows] == [0.092, 0.010, 0.0]


def test_condorcet():
    out = load("condorcet").main()
    assert [round(out[v][0], 4) for v in (11, 101)] == [0.7535, 0.9791]
    assert [round(out[v][1], 4) for v in (11, 101, 1001)] == [0.7074, 0.8654, 0.88]


def test_leaf_size():
    rows = load("leaf_size").main()
    assert [round(r[1], 3) for r in rows] == [0.857, 0.853, 0.844, 0.825, 0.803]
    assert [round(r[2], 3) for r in rows] == [0.848, 0.853, 0.841, 0.817, 0.795]


def test_batch_bootstrap():
    score, covered = load("batch_bootstrap").main()
    assert round(score, 3) == 0.464 and covered == 1.0


@pytest.mark.reference
def test_drop_column():
    (base, drops), (base2, drops2) = load("drop_column").main()
    assert [round(d, 3) for d in drops] == [0.137, 0.026, 0.008, 0.007, 0.005, -0.001]
    assert round(drops2[0], 3) == 0.0 and round(drops2[-1], 3) == 0.003


def test_line_plus_forest():
    out, errors = load("line_plus_forest").main()
    assert [round(v, 2) for v in out[2][1:]] == [59.70, 21.06, 59.02, 60.32]
    assert [round(e, 3) for e in errors] == [0.196, 0.698, 0.196]


@pytest.mark.reference
def test_committee():
    c = load("committee")
    sigma2, rho, rows, curve, enough = c.main(4)
    assert (round(sigma2, 4), round(rho, 3), enough) == (0.1603, 0.020, 74)
    assert [round(r[1], 4) for r in rows] == [0.1522, 0.0337, 0.0094, 0.0048]
    sigma2, rho, rows, curve, enough = c.main(20)
    assert (round(sigma2, 4), round(rho, 3), enough) == (0.1335, 0.061, 76)


def test_committee_small():
    sigma2, rho = load("committee").small()
    assert 0.05 < sigma2 < 0.25 and -0.2 < rho < 0.5
