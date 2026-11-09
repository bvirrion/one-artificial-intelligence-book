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


def test_wet_by_hand():
    assert load("wet_by_hand").main() == (0.1778, 0.2272, 0.439, 0.439)


def test_count_numbers():
    assert load("count_numbers").main() == (1023, 40, 15, 8)


def test_forward_by_hand():
    rows, total, same, loaded = load("forward_by_hand").main()
    assert rows == [[0.111111, 0.166667], [0.02037, 0.077778], [0.004522, 0.007102]]
    assert (total, same, loaded) == (0.011623, True, 0.611)


def test_neighbour_effect():
    assert load("neighbour_effect").main() == (0.679, 0.377, 0.863, 0.3)


def test_weighting():
    assert load("weighting").main() == (0.4444, 0.0254, 0.0015, 0.0308, 0.0019)


def test_decoders():
    means, wins = load("decoders").main()
    assert means == [0.823, 0.805, 128.3, 88.95, 31.65] and wins == 17


def test_scaled_check():
    assert load("scaled_check").main() == (2.4404e-232, -533.307578, -533.307578)


def test_fixed_emissions():
    n, ll, A, _ = load("fixed_emissions").main()
    assert (n, ll, A) == (85, -8708.14, [[0.944, 0.056], [0.119, 0.881]])


def test_audit():
    drift, start, predicted, median, mean, within, never, caught = load("audit").main()
    assert (drift, start, predicted, median, mean, within, never, caught) == (
        0.2939, 0.119, 14.3, 15.0, 20.2, 0.644, 0, 0.251)
    assert abs(median - predicted) < 2 and within > 0.6  # the named result, as a check
