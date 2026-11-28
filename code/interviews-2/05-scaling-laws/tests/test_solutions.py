"""Every number printed in the answers to Book 21, chapter 5 (Scaling Laws): power-law arithmetic, the optimum of an
invented law with a floor, isoFLOP penalties, sizing with inference, fits and bootstrap bands on seeded runs with
lab.scaling, an embedding-count artefact, and accuracy as a steep function of the loss."""

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "python"))

import iv_scaling as sc  # noqa: E402

NONNUMERIC = {16: "why intermediate checkpoints of a cosine run bias a data exponent: reasoning, no number"}


def test_q1():
    a = math.log10(0.4 / 0.3)
    assert round(a, 3) == 0.125 and round(0.3 * 0.75, 3) == 0.225
    assert 2**8 == 256 and round(1e8 * 2 ** (1 / a) / 1e10, 1) == 2.6


def test_q2():
    assert round(100 * (1 - 2**-0.05), 1) == 3.4 and round(0.9**-20, 1) == 8.2


def test_q3():
    assert round(2.6 * 2.6 / 3, 3) == 2.253 and round(2.6 * (2.6 / 3) ** 2, 3) == 1.953
    e = (7.2 - 6.76) / (5.4 - 5.2)
    assert round(e, 6) == 2.2 and round(math.log10(2), 3) == 0.301 and round(e + 0.1, 6) == 2.3


def test_q4():
    assert round(math.sqrt(2), 2) == 1.41


def test_q5():
    n1 = 1e13 / 20
    assert n1 == 5e11 and 6 * n1 * 1e13 == 3e25
    n4 = 4e13 / 20
    assert n4 == 2e12 and round(6 * n4 * 4e13 / 1e26, 1) == 4.8 and (4.8e26 / 3e25) == 16


def test_q6():
    n, d, loss = sc.optimum(1e23)
    assert round(n / 1e10, 2) == 2.75 and round(d / 1e11, 2) == 6.05 and round(d / n) == 22 and round(loss, 3) == 2.083
    n, d, loss = sc.optimum(1e24)
    assert round(n / 1e10, 2) == 8.39 and round(d / 1e12, 2) == 1.99 and round(d / n, 1) == 23.7
    assert round(loss, 3) == 1.998
    assert round(0.30 / 0.62, 3) == 0.484 and round(0.32 / 0.62, 3) == 0.516 and round(10 ** (0.02 / 0.62), 3) == 1.077


def test_q7():
    c = 1e23
    _, _, base = sc.optimum(c)
    pen = {f: sc.off_optimum(c, f) for f in (0.25, 0.5, 2, 4)}
    assert round(base, 4) == 2.0829 and round(pen[0.5], 4) == 0.0066 and round(pen[2], 4) == 0.0065
    assert round(base + pen[0.5], 4) == 2.0895 and round(base + pen[2], 4) == 2.0894
    assert round(base + pen[4], 3) == 2.109 and round(base + pen[0.25], 3) == 2.110
    assert round(sc.compute_for_loss(base + pen[0.5]) / c, 2) == 0.86
    assert round(sc.compute_for_loss(base + pen[4]) / c, 2) == 0.56
    assert round(pen[4] / pen[2]) == 4


def test_q8():
    _, _, target = sc.optimum(1e23)
    n, d, total = sc.lifetime_optimum(target, 1e13)
    assert round(n / 1e9, 1) == 9.8 and round(d / 1e12, 2) == 2.78 and round(d / n) == 284
    assert round(6 * n * d / 1e23, 2) == 1.64 and round(2 * n * 1e13 / 1e23, 2) == 1.96 and round(total / 1e23, 2) == 3.60
    n0, _, _ = sc.optimum(1e23)
    opt_total = 1e23 + 2 * n0 * 1e13
    assert round(opt_total / 1e23, 2) == 6.51 and round(100 * (1 - total / opt_total)) == 45
    assert round(100 * 2 * n0 * 1e13 / opt_total) == 85


def test_q9():
    rows = sc.runs()
    floor, line = sc.fits(rows)
    n, d, _ = sc.optimum(1e23)
    assert round(floor.predict(n, d), 3) == 2.087 and round(line.predict(n, d), 3) == 1.488
    assert round(floor.rmse, 3) == 0.008 and round(line.rmse, 3) == 0.075
    p = floor.params
    assert round(p["E"], 3) == 1.806 and round(p["a"], 3) == 0.326 and round(p["b"], 3) == 0.296
    assert round(p["A"]) == 331 and round(p["B"]) == 464
    res = {round(r["parameters"] / 1e6): r["held_out"] - line.predict(r["parameters"], r["tokens_seen"])
           for r in rows if r["budget"] == 1e17}
    ends, mid = [res[9], res[138]], res[34]
    assert all(round(e, 2) >= 0.14 for e in ends) and round(mid, 2) == -0.07  # the U across one budget


def test_q10():
    assert round(2.4 / 4.0 / math.log(2), 3) == 0.866 and round(2.0 / 3.2 / math.log(2), 3) == 0.902
    assert 2.0 / 3.2 == 0.625


def test_q11():
    losses = [2.624, 2.377, 2.204, 2.083, 1.998]
    assert [round(sc.loss_at_compute(c), 3) for c in (1e20, 1e21, 1e22, 1e23, 1e24)] == losses
    assert [round(100 * float(sc.accuracy(x)), 1) for x in losses] == [25.1, 38.2, 90.4, 99.0, 99.8]
    assert round((2.377 - 2.3) / 0.05, 2) == 1.54 and round(0.75 / (1 + math.exp(1.54)), 3) == 0.132
    assert round(0.75 / (1 + math.exp(-1.92)), 3) == 0.654 and round(2.377 - 2.204, 2) == 0.17


def test_q12():
    assert round(0.9 ** (-1 / 0.32), 2) == 1.39
    old9, new9 = 300 * 1e9**-0.32, 300 * 1e9**-0.33
    old11, new11 = 300 * 1e11**-0.32, 300 * 1e11**-0.33
    assert round(old9, 3) == 0.395 and round(new9, 3) == 0.321 and round(old11, 3) == 0.091 and round(new11, 3) == 0.070
    assert round((old9 / new9) ** (1 / 0.32), 2) == 1.91 and round((old11 / new11) ** (1 / 0.32), 2) == 2.21


def test_q13():
    n, d, _ = sc.optimum(1e23)
    t_n, t_d = 300 * n**-0.32, 500 * d**-0.30
    assert round(t_n, 4) == 0.1369 and round(t_d, 4) == 0.1460 and round(t_n / t_d, 4) == 0.9375
    assert round(2 ** (1 / 0.3), 1) == 10.1 and round(t_d / 2, 3) == 0.073


def test_q14():
    rows = sc.runs()
    n, d, true = sc.optimum(1e23)
    (lo, hi), s = sc.band(rows, n, d)
    assert round(lo, 3) == 2.042 and round(hi, 3) == 2.135 and lo < true < hi and round(hi - lo, 2) == 0.09
    e_lo, e_hi = np.percentile(s.param("E"), [5, 95])
    assert round(e_lo, 2) == 1.72 and round(e_hi, 2) == 1.90
    assert round(np.corrcoef(s.param("E"), s.param("a"))[0, 1], 2) == 0.85
    assert np.corrcoef(s.param("E"), s.param("a"))[0, 1] > 0  # a higher floor goes with a steeper exponent


def test_q15():
    rows, slope_total, slope_body = sc.embedding_artefact()
    assert round(slope_total, 2) == 0.69 and round(slope_body, 2) == 0.32
    assert rows[0][1] == 49_152 and rows[0][2] - rows[0][1] == 6_400_000
    assert round(100 * (rows[0][2] - rows[0][1]) / rows[0][2]) == 99
    assert round(rows[-1][1] / 1e8, 1) == 2.0 and round((rows[-1][2] - rows[-1][1]) / 1e8, 1) == 1.0
    assert round((rows[-1][2] - rows[-1][1]) / rows[-1][2], 2) == 0.34
    assert rows[-1][1] // rows[0][1] == 4096 and round(rows[-1][2] / rows[0][2]) == 47


def test_q17():
    assert round(10**0.05, 3) == 1.122 and round(10**-0.05, 3) == 0.891
    assert round(0.283 * (10**0.05 - 1), 3) == 0.035 and round(0.283 * (1 - 10**-0.05), 3) == 0.031


def test_q18():
    assert 0.75 / (4 * 0.05) == 3.75 and round(3.75 * 0.02, 3) == 0.075
    lo, mid, hi = sc.compute_for_loss(2.32), sc.compute_for_loss(2.3), sc.compute_for_loss(2.28)
    assert round(mid / 1e21, 1) == 2.5 and round(lo / 1e21, 1) == 2.0 and round(hi / 1e21, 1) == 3.3
    assert round(hi / lo, 2) == 1.68


def test_q19():
    n = 1e24 / 6e12
    assert round(n / 1e11, 2) == 1.67 and round(sc.loss(n, 1e12), 4) == 2.0025
    assert round(sc.optimum(1e24)[2], 3) == 1.998 and round(sc.loss(n, 1e12) - sc.optimum(1e24)[2], 4) == 0.0045


def test_q20():
    n0, d0, l0 = sc.optimum(1e24)
    assert round(2 * n0 * 1e13 / 1e24, 2) == 1.68 and round((1e24 + 2 * n0 * 1e13) / 1e24, 1) == 2.7
    n = 5e10
    d = 1e24 / (6 * n)
    assert round(d / 1e12, 1) == 3.3 and round(sc.loss(n, d), 4) == 2.0006 and round(sc.loss(n, d) - l0, 4) == 0.0026
    assert round((1e24 + 2 * n * 1e13) / 1e24, 1) == 2.0 and round(d / n) == 67
    assert round(1e24 / (6 * 4e12) / 1e10, 1) == 4.2
    (lo, hi), _ = sc.band(sc.runs(), n0, d0)
    assert round(lo, 3) == 1.950 and round(hi, 3) == 2.060
