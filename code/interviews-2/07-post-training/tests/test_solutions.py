"""Every number printed in the answers to Book 21, chapter 7 (Post-training): loss masks and packing, Bradley-Terry and
DPO by autograd, memory and FLOPs of RLHF and distillation, KL estimators on seeded samples, the KL-regularised
optimum, a seeded toy policy under DPO, label noise, best-of-n with one reward model and an ensemble, rater agreement, sycophancy and refusal thresholds."""

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "python"))

import iv_post as po  # noqa: E402

NONNUMERIC = {29: "why DPO on another model's pairs lowers the loss without improving samples: reasoning, no number"}


def test_q1():
    assert 400 / 500 == 0.8 and round(100 * 1000 / 1010, 1) == 99.0 and round(100 * 10 / 1010, 1) == 1.0


def test_q2():
    assert round(100 * (1 - 600 / 2048), 1) == 70.7 and round(2048 / 600, 1) == 3.4


def test_q3():
    p, loss, gc, gr = po.bt(1.3, 0.4)
    assert round(p, 3) == 0.711 and round(loss, 3) == 0.341 and round(gc, 3) == -0.289 and round(gr, 3) == 0.289


def test_q4():
    assert round(0.7 * 0.3 * (1.96 / 0.02) ** 2) == 2017


def test_q5():
    assert 16 * 7e9 / 1e9 == 112 and 2 * 7e9 / 1e9 == 14 and 2 * 112 + 2 * 14 == 252


def test_q6():
    loss, w, gc, gr = po.dpo(0.5, -0.3, 0.1)
    assert round(loss, 3) == 0.654 and round(w, 3) == 0.480 and round(gc, 3) == -0.048 and round(gr, 3) == 0.048


def test_q7():
    assert round(0.1 * -2.0, 2) == -0.20 and round(0.1 * -6.0, 2) == -0.60 and round(-0.2 + 0.6, 2) == 0.4


def test_q8():
    draws = 10_000 / 0.15
    assert round(draws) == 66_667 and round(draws * 400 / 1e7, 2) == 2.67
    assert round(draws * 400 * 2 * 7e10 / 1e18, 1) == 3.7


def test_q9():
    assert 50_000 * 2 == 100_000 and 1e9 * 1e5 / 1e12 == 100 and 20 * (4 + 2) == 120 and 1e9 * 120 / 1e9 == 120


def test_q10():
    assert round(100 * 96 / 576, 1) == 16.7 and round(480 / 576 * 1.8, 2) == 1.50


def test_q11():
    a = po.agreement_to_truth(0.7)
    assert round(a, 3) == 0.816 and round(100 * (a - 0.7), 1) == 11.6


def test_q12():
    assert round(0.002 * 300, 3) == 0.6 and round(po.sigmoid(0.6), 3) == 0.646


def test_q13():
    def g(d):
        return d * (1 - 0.25 * d)

    assert g(2) == 1.0 and g(3) == 0.75 and g(4) == 0


def test_q14():
    exact, m1, m3, s1, s3, neg = po.kl_estimators([0.5, 0.3, 0.15, 0.05], [0.4, 0.3, 0.2, 0.1])
    assert round(exact, 4) == 0.0338 and round(m1, 4) == 0.0344 and round(m3, 4) == 0.0337
    assert round(s1, 3) == 0.245 and round(s3, 3) == 0.065 and round(100 * neg, 1) == 19.8


def test_q15():
    rewards = [-0.05 * x for x in (0.2, -0.1, 0.3, 0.1)]
    rewards[-1] += 1.0
    returns = [sum(rewards[i:]) for i in range(4)]
    assert [round(r, 3) for r in rewards] == [-0.010, 0.005, -0.015, 0.995]
    assert [round(r, 3) for r in returns] == [0.975, 0.985, 0.980, 0.995]
    assert round(0.05 * (0.2 - 0.1 + 0.3 + 0.1), 3) == 0.025


def test_q16():
    assert 6 + 6 + 2 + 2 == 16 and round(100 * 2 / 18) == 11


def test_q17():
    assert round(math.log(3) / 0.1, 1) == 11.0 and round(math.log(3) / 0.5, 1) == 2.2 and round(math.log(3), 3) == 1.099


def test_q18():
    assert 16 * 7e9 / 1e9 == 112


def test_q19():
    t, u, s = [0.45, 0.45, 0.05, 0.05], [0.25] * 4, [0.85, 0.05, 0.05, 0.05]

    def kl(p, q):
        return sum(a * math.log(a / b) for a, b in zip(p, q, strict=True))

    assert round(kl(t, u), 3) == 0.368 and round(kl(t, s), 3) == 0.703
    assert round(kl(s, t), 3) == 0.431 and round(kl(u, t), 3) == 0.511
    assert s[2] + s[3] == 0.1 and round(s[2], 2) == 0.05 and t[1] == 0.45  # the second mode, rarely


def test_q20():
    assert round(100 * (0.8 * 0.78 + 0.2 * 0.30), 1) == 68.4 and 800 * 0.78 + 200 * 0.3 == 684


def test_q21():
    missed, benign, _ = po.refusal_cost(0.02, 0.99, 0.03, 100)
    harmful_refused = 20 - missed
    assert round(harmful_refused, 1) == 19.8 and round(benign, 1) == 29.4
    assert round((harmful_refused + benign) / 10, 2) == 4.92 and round(100 * benign / (harmful_refused + benign), 1) == 59.8


def test_q22():
    values = [po.best_of_n(n) for n in (4, 16, 64)]
    assert [round(m, 2) for m, _, _ in values] == [1.03, 1.77, 2.34]
    assert all(abs(m - s) < 0.01 for m, s, _ in values)
    assert [round(k, 2) for _, _, k in values] == [0.64, 1.84, 3.17]


def test_q23():
    gen, train = 2 * 7e10 * 1e9, 6 * 7e9 * 1e9
    assert gen == 1.4e20 and round(train / 1e19, 1) == 4.2 and round(gen / train, 1) == 3.3


def test_q24():
    fell, both, out = po.dpo_toy_share(200, similarity=0.9)
    med = sorted(o[0] for o in out)
    margins = sorted(o[2] for o in out)
    assert round(100 * fell) == 99 and fell == both
    assert round((med[99] + med[100]) / 2, 1) == -4.1 and round((margins[99] + margins[100]) / 2, 1) == 5.8
    fell0, _, out0 = po.dpo_toy_share(200, similarity=0.0)
    med0 = sorted(o[0] for o in out0)
    assert round(100 * fell0, 1) == 33.5 and round((med0[99] + med0[100]) / 2, 1) == 1.8


def test_q25():
    a = po.agreement_to_truth(0.75)
    assert round(a, 3) == 0.854 and round(po.judge_accuracy(0.80, a), 3) == 0.924 and round(1 - a, 3) == 0.146


def test_q26():
    m = po.best_of_n(16)[0]
    assert round(m / math.sqrt(2), 2) == 1.25 and round(m * math.sqrt(2), 2) == 2.50
    assert round(m / math.sqrt(1.2), 2) == 1.61 and round(m / math.sqrt(1.6), 2) == 1.40 and round(m, 3) == 1.766
    one, reported, mean = po.ensemble_bon(shared=0.0)
    assert abs(one - 1.25) < 0.01 and abs(reported - 2.50) < 0.01 and abs(mean - 1.61) < 0.01
    assert abs(po.ensemble_bon(shared=0.5)[2] - 1.40) < 0.01


def test_q27():
    a = po.logit(0.58) - 0.24
    assert round(a, 4) == 0.0828 and round(100 * po.sigmoid(a), 1) == 52.1


def test_q28():
    rows = [po.tilted([0.25] * 4, [0, 0, 0, 1], b) for b in (0.1, 0.5, 1.0)]
    assert round(rows[0][0][3], 5) == 0.99986 and round(rows[0][1], 4) == 0.9999 and round(rows[0][2], 3) == 1.385
    assert round(rows[1][0][3], 3) == 0.711 and round(rows[1][2], 3) == 0.468
    assert round(rows[2][0][3], 3) == 0.475 and round(rows[2][2], 3) == 0.118


def test_q30():
    at100 = [po.refusal_cost(0.02, r, f, 100)[2] for r, f in ((0.99, 0.03), (0.97, 0.01), (0.90, 0.003))]
    at10 = [po.refusal_cost(0.02, r, f, 10)[2] for r, f in ((0.99, 0.03), (0.97, 0.01), (0.90, 0.003))]
    assert [round(c, 1) for c in at100] == [49.4, 69.8, 202.9] and [round(c, 1) for c in at10] == [31.4, 15.8, 22.9]


def test_q31():
    p = 0.8 * po.sigmoid(3) + 0.2 * po.sigmoid(-3)
    assert round(po.sigmoid(3), 3) == 0.953 and round(p, 3) == 0.772
    assert round(po.noisy_margin(3, 0.2), 2) == 1.22 and round(3 / po.noisy_margin(3, 0.2), 1) == 2.5
    scale = 3 / po.noisy_margin(3, 0.2)  # r_noisy = r_true / scale, so beta acts as scale * beta in true units
    assert round(scale, 2) == 2.46


def test_q32():
    kept = 0.05 * 0.1 + 0.95 * 0.98
    assert round(kept, 3) == 0.936 and round(100 * 0.005 / kept, 2) == 0.53 and round(100 * (1 - kept), 1) == 6.4


def test_q33():
    assert 1000 * 60 / 10 == 6000 and 1000 * 60 == 60_000


def test_q34():
    assert round(1000 * 10 / 60) == 167 and 30_000 / 60 == 500 and 1000 - 167 - 500 == 333


def test_q35():
    assert 0.4 * 300 == 120 and round(0.8 * (0.22 - 0.12) * 100) == 8
