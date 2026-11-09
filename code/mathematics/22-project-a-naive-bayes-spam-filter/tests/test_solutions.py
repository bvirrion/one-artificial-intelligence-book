"""The numbers the solutions quote, recomputed from the exercise scripts."""
import math
import runpy
from pathlib import Path

import pytest

EX = Path(__file__).resolve().parents[1] / "exercises"


def run(name, capsys):
    runpy.run_path(str(EX / f"{name}.py"), run_name="__main__")
    return capsys.readouterr().out


def test_by_hand():
    odds = 0.13 / 0.87 * (0.010 / 0.0005) * (0.0004 / 0.004) * (0.012 / 0.003)
    assert odds == pytest.approx(1.195, abs=5e-4)
    assert odds / (1 + odds) == pytest.approx(0.545, abs=5e-4)


def test_unseen(capsys):
    out = run("unseen", capsys)
    for piece in ("not spam 37492, spam 8979, vocabulary 1288", "by 3.777", "skip unseen: lost 11, let through 22",
                  "keep unseen: lost 11, let through 19", "unseen word: 113"):
        assert piece in out


def test_prior(capsys):
    out = run("prior", capsys)
    assert "0.1311" in out and "lost 53, let through 13, accuracy 0.9560" in out
    assert math.log(1) - math.log(0.1311 / 0.8689) == pytest.approx(1.89, abs=0.005)


def test_binary(capsys):
    out = run("binary", capsys)
    assert "accuracy 0.9740   flagged and right 0.9494   caught 0.8492" in out


def test_lse(capsys):
    out = run("lse", capsys)
    for piece in ("0.6931", "-1123.0000", "1000.4076", "1.9078", "all minus infinity: nan"):
        assert piece in out


def test_doubled(capsys):
    out = run("doubled", capsys)
    for piece in ("0.824", "0.915", "log-odds 4.1462, said twice 10.1834", "prior's: 10.1834"):
        assert piece in out


def test_curve(capsys):
    out = run("curve", capsys)
    for piece in ("0.7789", "0.7286", "0.8342", "0.7839", "0.8241", "0.8492", "0.8593", "0.8894"):
        assert piece in out


def test_defence(capsys):
    out = run("defence", capsys)
    for piece in ("0.0352", "0.8392", "0.0452", "0.8643", "0.4020", "0.7889", "0.3417"):
        assert piece in out


def test_cost(capsys):
    out = run("cost", capsys)
    for piece in ("0.9091", "0.9901", "0.9990", "2.303", "4.605", "6.908",
                  "11      22    33   0.482906    31             34",
                  "3      35    65   0.978472    42             69   (threshold 0.8365: lost 4, through 29)",
                  "429", "4029", "between 0.5 and 0.999: 54", "temperature fitted on validation: 1.51",
                  "below 0.01 1087 messages, 4 spam, expected 1.0", "below 0.01 864 messages, 2 spam, expected 1.6",
                  "11      22    33              11      22    33", "3      35    65               1      40    50",
                  "0      50    50               0      67    67", "0      65    65               0      83    83",
                  "not spam in the test set: 1301", "0.0023"):
        assert piece in out
    assert 3 / (65 / (1000 * 1301)) == pytest.approx(60_000, rel=0.01)


def test_long_message_arithmetic():
    per_word = 1123.0 / 231
    assert per_word == pytest.approx(5, abs=0.2)
    assert math.log(5e-324) == pytest.approx(-744, abs=1)
    assert 744 / per_word == pytest.approx(150, abs=10)
    assert 1292.4 - 1123.0 == pytest.approx(169, abs=0.5)
