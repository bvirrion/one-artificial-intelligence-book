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


def test_light_counts():
    assert load("light_counts").main() == {
        "light": ({"NOUN": 247, "ADJ": 138, "VERB": 57}, "NOUN"),
        "back": ({"NOUN": 73, "ADJ": 67, "ADV": 61}, "NOUN"),
        "that": ({"DET": 684, "SCONJ": 280, "PRON": 172}, "DET")}


def test_unseen_mass():
    assert load("unseen_mass").main() == {
        "NOUN": (10394, 5328, 9.152e-06, 9.152e-06), "SCONJ": (504, 5328, 9.645e-05, 9.645e-05),
        "once": (0.000101, 5.88e-05, 0.134, 0.0795, 0.293, 0.991, 3.94e-06, 4.63e-06)}


def test_sentence_accuracy():
    assert load("sentence_accuracy").main() == (0.9908, 0.912, 10.2, 0.91)


def test_no_transitions():
    assert load("no_transitions").main() == (0.975, 0.8667, 0.8667)


def test_suffix_settings():
    out = load("suffix_settings").main()
    assert out == {(1, 1): 0.9478, (1, 2): 0.9478, (1, 10): 0.9478, (1, 1000): 0.8996,
                   (2, 1): 0.9765, (2, 2): 0.9765, (2, 10): 0.9765, (2, 1000): 0.9765,
                   (4, 1): 0.9687, (4, 2): 0.9648, (4, 10): 0.9648, (4, 1000): 0.97,
                   (6, 1): 0.9322, (6, 2): 0.9348, (6, 10): 0.9283, (6, 1000): 0.9374}
    assert max(out, key=out.get)[0] == 2


def test_one_to_one():
    assert load("one_to_one").main() == (0.787, 0.635)


def test_merialdo():
    scores = load("merialdo").main()
    assert scores == [0.9147, 0.9412, 0.967, 0.9681, 0.9678, 0.9691, 0.9661, 0.9625, 0.9549, 0.951, 0.9508]
    assert scores.index(max(scores)) == 5


def test_noise_ceiling():
    assert load("noise_ceiling").main() == {0.03: 0.9908, 0.0: 0.9955}


def test_unseen_cost():
    out = load("unseen_cost").main()
    assert out == {100: (0.276, 0.9147, 0.895, 0.9779, 0.686), 400: (0.198, 0.9393, 0.862, 0.9819, 0.638),
                   1000: (0.145, 0.9581, 0.818, 0.9863, 0.521), 4000: (0.075, 0.975, 0.715, 0.9908, 0.287)}
    assert out[4000][2] > 0.7 and out[4000][0] < 0.08 and out[400][2] > 0.85 and out[400][0] < 0.2
    assert out[4000][4] < 0.3
