"""The numbers the solutions quote, recomputed from the exercise scripts."""
import math
import runpy
from pathlib import Path

import pytest
from scipy.stats import t

CH = Path(__file__).resolve().parents[1]
EX = CH / "exercises"


def run(name, capsys):
    runpy.run_path(str(EX / f"{name}.py"), run_name="__main__")
    return capsys.readouterr().out


def test_exp_rate(capsys):
    assert "1 / mean = 2.55170   by search: 2.55170" in run("exp_rate", capsys)


def test_std_bias(capsys):
    out = run("std_bias", capsys)
    assert "0.9999" in out and "0.9398" in out and "exact: 0.9400" in out


def test_uniform_bound(capsys):
    out = run("uniform_bound", capsys)
    for piece in ("mean 8.9972   mean squared error 1.8257", "mean 9.9969   mean squared error 1.0125",
                  "mean squared error 3.7163"):
        assert piece in out
    assert 2 * 100 / (10 * 11) == pytest.approx(1.818, abs=5e-4)
    assert 100 / 99 == pytest.approx(1.010, abs=5e-4)
    assert 100 / 27 == pytest.approx(3.704, abs=5e-4)


def test_add_k(capsys):
    out = run("add_k", capsys)
    for piece in ("-1.7375", "-1.6908", "-1.6652", "-1.6585", "-1.6607", "-1.6774", "-1.7347", "-1.5945"):
        assert piece in out


@pytest.mark.reference
def test_corr_boot(capsys):
    out = run("corr_boot", capsys)
    for piece in ("0.7207", "0.0707", "0.1065", "0.1025"):
        assert piece in out
    assert (1 - 0.7207 ** 2) / math.sqrt(39) == pytest.approx(0.077, abs=5e-4)


def test_mse_variance(capsys):
    out = run("mse_variance", capsys)
    for piece in ("0.4974", "0.3587", "0.3327", "0.5000", "0.3600", "0.3333"):
        assert piece in out


def test_block_length(capsys):
    out = run("block_length", capsys)
    for piece in ("0.492", "0.695", "0.848", "0.845", "0.805", "0.545", "0.3536", "0.1179"):
        assert piece in out
    assert math.erf(1.96 / 3 / math.sqrt(2)) == pytest.approx(0.49, abs=0.005)


def test_test_set(capsys):
    out = run("test_set", capsys)
    for piece in ("0.0110", "0.0316", "[0.8385, 0.8815]", "covers 0.9494", "from 838 to 880", "[0.8380, 0.8800]",
                  "bootstrap covers 0.9535", "covers 0.6354", "all correct: 0.3642", "above 1: 0.6181",
                  "unpaired se 0.0153   paired se 0.0063", "[-0.0020, 0.0220]", "separately 0.0152",
                  "9632", "paired: 1600", "80%: 3140", "excludes 0 in 0.519", "excludes 0 in 0.803", "n = 9604"):
        assert piece in out


def test_interview_numbers():
    assert 1 / 0.975 ** (1 / 50) == pytest.approx(1.0005, abs=5e-5)
    assert 1 / 0.025 ** (1 / 50) == pytest.approx(1.0766, abs=5e-5)
    assert 2 * t.cdf(1.96, 29) - 1 == pytest.approx(0.94, abs=0.001)
    assert 1 - 0.98 ** 30 == pytest.approx(0.45, abs=0.01)
