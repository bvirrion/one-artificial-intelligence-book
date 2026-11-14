"""What ch. 24 relies on, with no training: the metrics on known replies, the emergence
score on known curves, and the bootstrap equivalence test on known samples."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from grading import digits_right, edit, emergence, resample, tokens, tost  # noqa: E402


def test_tokens_and_edit():
    assert tokens("12345") == list("12345") and tokens("12345", 3) == ["12", "345"]
    assert edit(list("12345"), list("12345")) == 0 and edit(list("12345"), list("1245")) == 1
    assert edit(tokens("12345", 3), tokens("12346", 3)) == 1
    assert edit(list("kitten"), list("sitting")) == 3


def test_digits_right():
    assert digits_right("12345", "12345") == 1 and digits_right("12355", "12345") == 0.8
    assert digits_right("2345", "12345") == 0.8


def test_emergence():
    assert emergence([0, 1, 2, 3, 4]) == 4 and emergence([4, 3, 2, 1, 0]) == -4
    assert emergence([0, 0.01, 0.02, 0.9, 0.91]) > 50


def test_tost():
    near = resample(lambda cols: sum(cols[0]) / len(cols[0]), [[0.01, -0.01] * 200])
    assert tost(near, 0.05)[2] and not tost(near, 0.0003)[2]
