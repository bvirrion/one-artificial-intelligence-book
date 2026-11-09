"""The numbers the solutions quote, recomputed from the exercise scripts."""
import importlib.util
import math
import runpy
from pathlib import Path

import pytest
from scipy.stats import beta

CH = Path(__file__).resolve().parents[1]
EX = CH / "exercises"


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth19x_{name}", EX / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(name, capsys):
    runpy.run_path(str(EX / f"{name}.py"), run_name="__main__")
    return capsys.readouterr().out


def test_counting_ten_thousand():
    assert 99 / (99 + 99) == 0.5


def test_negative_result():
    ratio = 0.01 / 0.99
    assert ratio == pytest.approx(0.0101, abs=5e-5)
    odds = ratio / 999
    assert 1 / odds == pytest.approx(99_000, rel=0.01)


def test_beta_two_two():
    assert (2 + 3) / (2 + 2 + 4) == 0.625


def test_rule_of_succession_exact():
    for h in range(11):
        num = math.factorial(h + 1) * math.factorial(10 - h) / math.factorial(12)
        den = math.factorial(h) * math.factorial(10 - h) / math.factorial(11)
        assert num / den == pytest.approx((h + 1) / 12)


@pytest.mark.reference
def test_succession_digits(capsys):
    out = run("succession", capsys)
    for piece in ("0.0839", "0.1680", "0.5003", "0.8330", "0.9170"):
        assert piece in out


def test_fair_or_biased_drift():
    m = load("fair_or_biased")
    drift = 0.6 * m.STEP_HEADS + 0.4 * m.STEP_TAILS
    assert drift == pytest.approx(0.02014, abs=5e-6)
    assert m.GOAL / drift == pytest.approx(228, abs=0.5)


@pytest.mark.reference
def test_fair_or_biased_digits(capsys):
    out = run("fair_or_biased", capsys)
    assert "median flips 190, mean 226, decided 'biased' 0.9918" in out
    assert "median flips 188, mean 224, decided 'biased' 0.0083" in out


def test_coverage_at_small_bias(capsys):
    out = run("coverage", capsys)
    for piece in ("0.8191", "0.9290", "0.9237", "0.9782"):
        assert piece in out
    assert beta.ppf(0.025, 2, 10) == pytest.approx(0.023, abs=5e-4)
    assert 10 * 0.02 * 0.98 ** 9 == pytest.approx(0.17, abs=0.005)


def test_screening(capsys):
    m = load("screening")
    one = m.S / (1 - m.C)
    expected_one = [0.0010, 0.0098, 0.0902, 0.5000, 0.8390]
    expected_two = [0.0893, 0.4950, 0.9075, 0.9900, 0.9981]
    expected_shared = [0.0012, 0.0121, 0.1092, 0.5530, 0.8657]
    shared = m.S ** 2 / (m.TRAIT + (1 - m.TRAIT) * m.SLIP ** 2)
    for prior, a, b, c in zip((1e-5, 1e-4, 1e-3, 1e-2, 0.05), expected_one, expected_two, expected_shared, strict=True):
        assert m.ppv(prior, one) == pytest.approx(a, abs=5e-5)
        assert m.ppv(prior, one ** 2) == pytest.approx(b, abs=5e-5)
        assert m.ppv(prior, shared) == pytest.approx(c, abs=5e-5)
    assert shared == pytest.approx(122.45, abs=0.005)
    assert m.crossing(one) == pytest.approx(0.01)
    assert m.crossing(one ** 2) == pytest.approx(1.020e-4, abs=5e-8)
    assert m.crossing(shared) == pytest.approx(0.0081, abs=5e-5)
    out = run("screening", capsys)
    for piece in ("0.999990", "0.4977", "0.0909", "10980 positives, 990 of them ill", "980 ill caught twice", " 100 healthy",
                  "0.998971"):
        assert piece in out
    assert 0.008 + 0.992 * 0.002 == pytest.approx(0.009984)


def test_interview_numbers():
    assert 99 / (99 + 9999) == pytest.approx(0.0098, abs=5e-5)
    low, high = beta.ppf([0.025, 0.975], 4, 1)
    assert low == pytest.approx(0.40, abs=0.005)
    assert high == pytest.approx(0.99, abs=0.005)
    assert 0.95 / 0.01 == pytest.approx(95)
    assert 95 ** 2 == 9025
