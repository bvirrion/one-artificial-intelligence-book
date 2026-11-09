"""The numbers the solutions quote, recomputed from the exercise scripts."""
import math
import runpy
import warnings
from pathlib import Path

import pytest

EX = Path(__file__).resolve().parents[1] / "exercises"


def run(name, capsys):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        runpy.run_path(str(EX / f"{name}.py"), run_name="__main__")
    return capsys.readouterr().out


def check(out, pieces):
    for piece in pieces:
        assert piece in out, piece


def test_coins(capsys):
    check(run("coins", capsys), ["0.0823 nats = 0.1187 bits", "0.0872 nats = 0.1258 bits", "1 - H(p) = 0.1187"])


def test_table(capsys):
    check(run("table", capsys), ["H(X) = 1.5710   H(Y) = 1.5710   H(X, Y) = 2.7464",
                                 "H(Y | X) = 1.1755   I(X; Y) = 0.3955", "I = 0.0e+00"])


def test_jensen(capsys):
    check(run("jensen", capsys), ["= 0.0050", "= 0.1249", "= 0.4987", "arithmetic mean 7.0000 >= geometric mean 4.0000"])


def test_miller(capsys):
    check(run("miller", capsys), ["N =    300: plug-in 1.4529   corrected +0.9922", "N =   1000: plug-in 0.5351   corrected +0.1967",
                                  "N =  10000: plug-in 0.0455   corrected +0.0004", "lag 10: plug-in 0.0083   corrected 0.0044",
                                  "lag 50: plug-in 0.0053   corrected 0.0015"])


def test_gaussian_mi(capsys):
    check(run("gaussian_mi", capsys), ["formula 0.0680   4 bins 0.0488   16 bins 0.0639   64 bins 0.0793",
                                       "formula 0.3219   4 bins 0.2325   16 bins 0.3071   64 bins 0.3342",
                                       "formula 1.1980   4 bins 0.7784   16 bins 1.1135   64 bins 1.1924"])
    assert 63 ** 2 / (2 * 200_000 * math.log(2)) == pytest.approx(0.0143, abs=5e-5)


def test_noisy(capsys):
    out = run("noisy", capsys)
    check(out, ["I(X; Z) = 0.6700   I(X; W) = 0.5633", "I(X; Z) = 0.4490   I(X; W) = 0.2638",
                "I(X; Z) = 0.1910   I(X; W) = 0.0496", "I(X; Z) = 0.0060   I(X; W) = 0.0060"])
    assert 52 ** 2 / (2 * 299_999 * math.log(2)) == pytest.approx(0.0065, abs=5e-5)


def test_separation(capsys):
    out = run("separation", capsys)
    for piece in ("peaks 5.5 apart: mean 0.000   sd 2.567", "peaks 6.0 apart: mean 2.984   sd 1.023   KL(q || p) 0.6888",
                  "peaks 2.0 apart: mean 0.000   sd 1.394", "peaks 5.0 apart: mean 0.000   sd 2.391"):
        assert piece in out, piece


def test_tied(capsys):
    check(run("tied", capsys), ["forward: a = 0.3500   (p1 + p2) / 2 = 0.3500",
                                "reverse: a = 0.3101", "= 0.3101", "reverse model [0.3101 0.3101 0.3798]"])


def test_ladder(capsys):
    out = run("ladder", capsys)
    check(out, ["4.2776   4.2776", "7.7315   3.4539", "10.5222   2.7907", "12.6148   2.0926", "14.1770   1.5622",
                "15.3544   1.1774", "16.2348   0.8804", "59891", "0.000, 0.002, 0.015, 0.044, 0.082, 0.103, 0.101",
                "+0.8128, +0.5465, +0.4161, -0.0048, -0.3895, -0.5242", "first character back: 0.458",
                "best order: 0.563"])
    assert 1 - 2.2014 / math.log2(53) == pytest.approx(0.616, abs=5e-4)
    assert 99 * 9 / (2 * 2_000 * math.log(2)) == pytest.approx(0.32, abs=5e-3)
