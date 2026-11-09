"""Every numerical answer in the solutions file, recomputed."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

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


def test_by_hand():
    assert load("by_hand").main() == (18.2698, 9.9244, 74.079, 0.5359, 0.1162, 0.5432)


def test_prior_scale():
    assert load("prior_scale").main() == {0.1: ((0.177, 0.2), 0.91), 1.0: ((1.164, 0.089), 1.55),
                                          10.0: ((1.289, 0.042), 1.6), 100.0: ((1.29, 0.041), 1.6),
                                          "least squares": (1.29, 0.041)}


def test_interval():
    assert load("interval").main() == (2.054, 1.549, -0.49, 4.6, 0.092)


def test_which_point():
    assert load("which_point").main() == ((2.55, 1.08, 0.16, 0.07, 3.25), (0.402, 0.72, 0.989, 0.998, 0.325), True)


def test_evidence_vs_cv():
    assert load("evidence_vs_cv").main() == (0.607, 20.0, (0.879, 0.265))


def test_log_rentals():
    assert load("log_rentals").main() == {"count": (0.913, (0.967, 0.951, 0.82)), "log": (0.978, (0.934, 1.0, 1.0)),
                                          "zeros": 6}


def test_map_is_ridge():
    assert load("map_is_ridge").main() == (200, True)


def test_student_t():
    assert load("student_t").main() == (0.805, 0.905, 2.353)


def test_how_far():
    out = load("how_far").main()
    assert out == (1.422, 8.159, 3.98, 4.04, 3.98, (0.0281, -0.0762, 0.0992), 0.0281)
    assert abs(out[2] - out[4]) < 0.05 and abs(out[5][0] - out[6]) < 1e-3 and out[3] > out[2]
