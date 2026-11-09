"""Every number the solutions print, recomputed along the printed path, and the scripts' outputs they quote."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/distributed/solutions/09-reducing-communication.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # without the generated links


def script(name, *args):
    return subprocess.run([sys.executable, str(HERE / "exercises" / name), *args], capture_output=True, text=True, check=True,
                          cwd=HERE / "exercises", env={**os.environ, "OMP_NUM_THREADS": "1"}).stdout


def test_exercise_1():
    n, p = 37_376, 4
    ring = 2 * (p - 1) / p * 4 * n
    payloads = {"top": 8 * int(0.01 * n), "int8": 4 + n, "sign": 4 + n // 8}
    assert ring == 224_256 and [3 * c for c in payloads.values()] == [8_952, 112_140, 14_028]
    limits = {k: 8 * n / c for k, c in payloads.items()}
    assert round(limits["top"], 1) == 100.2 and round(limits["sign"], 1) == 63.9 and round(limits["int8"], 3) == 7.999
    assert 7 * payloads["int8"] == 261_660 and 2 * 7 / 8 * 4 * n == 261_632
    assert "from 101 ranks on" in SOL and "from 64 ranks" in SOL and "261\\,660 bytes against the ring's 261\\,632" in SOL


def test_exercise_2():
    assert 300 * 32 == 75 * 128 == 9_600 and "9\\,600 windows" in SOL


def test_exercise_3():
    """Weights averaged after each step, each rank with its own velocity, follow gradient averaging; Adam's do not."""
    torch.manual_seed(0)
    ranks, dim, mu, eta = 4, 20, 0.9, 0.05
    a = [torch.randn(dim, dim, dtype=torch.float64) for _ in range(ranks)]
    a = [m @ m.T / dim for m in a]
    b = [torch.randn(dim, dtype=torch.float64) for _ in range(ranks)]

    def grads(w):
        return [ar @ w - br for ar, br in zip(a, b, strict=True)]

    w_avg, vs = torch.zeros(dim, dtype=torch.float64), [torch.zeros(dim, dtype=torch.float64) for _ in range(ranks)]
    w_ref, v_ref = w_avg.clone(), torch.zeros(dim, dtype=torch.float64)
    for _ in range(50):
        gs = grads(w_avg)
        vs = [mu * v + g for v, g in zip(vs, gs, strict=True)]
        w_avg = sum(w_avg - eta * v for v in vs) / ranks
        v_ref = mu * v_ref + sum(grads(w_ref)) / ranks
        w_ref = w_ref - eta * v_ref
    assert (w_avg - w_ref).abs().max() < 1e-12

    def adam_runs(average_weights):
        w = torch.zeros(dim, dtype=torch.float64)
        m, s = [torch.zeros(dim, dtype=torch.float64) for _ in range(ranks)], [torch.zeros(dim, dtype=torch.float64) for _ in range(ranks)]
        for _ in range(20):
            gs = grads(w)
            if not average_weights:
                gs = [sum(gs) / ranks] * ranks
            m = [0.9 * mr + 0.1 * g for mr, g in zip(m, gs, strict=True)]
            s = [0.999 * sr + 0.001 * g * g for sr, g in zip(s, gs, strict=True)]
            w = sum(w - 0.01 * mr / (sr.sqrt() + 1e-8) for mr, sr in zip(m, s, strict=True)) / ranks
        return w

    assert (adam_runs(True) - adam_runs(False)).abs().max() > 1e-3


@pytest.mark.reference
def test_exercise_4():
    text = script("topk_coverage.py")
    assert "validation 5.273; 9,771 of 37,376 weights ever updated (74% never)" in text
    assert "validation 4.673; 19,605 of 37,376 weights ever updated (48% never)" in text
    assert "9\\,771 of 37\\,376" in SOL and "19\\,605 (48\\,\\%" in SOL


@pytest.mark.reference
def test_exercise_5():
    text = script("sign_rates.py")
    for line in ("rate 1.000: validation nan; sign alone 4.850; all-reduce 4.319",
                 "rate 0.500: validation nan; sign alone 5.097; all-reduce 4.455",
                 "rate 0.250: validation 4.898; sign alone 5.232; all-reduce 4.744",
                 "rate 0.125: validation 5.107; sign alone 5.294; all-reduce 5.043"):
        assert line in text
    residual = [float(v) for v in re.findall(r"residual of rank 0\|\s+(\S+)", text)]
    sent = [float(v) for v in re.findall(r"mean sent\|\s+(\S+),", text)]
    assert residual == [0.233, 1.021, 2.909, 5.625, 8.869, 34.028] and sent == [0.074, 0.234, 0.784, 1.413, 2.935, 7.950]
    assert round(4.898 - 4.744, 2) == 0.15 and round(5.107 - 5.043, 2) == 0.06 and "within 0.15 and 0.06" in SOL
    assert "34.028 after steps 10 to 50" in SOL


def test_exercise_6():
    text = script("delay_bound.py")
    rows = re.findall(r"^\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)$", text, re.M)
    assert [r[1] for r in rows] == ["2.0000", "1.0000", "0.6180", "0.3473", "0.1845", "0.0952", "0.0483"]
    assert all(r[1] == r[2] for r in rows) and rows[-1][3] == "1.55" and round(math.pi / 2, 3) == 1.571
    assert 1 / 4 == 0.25 and "between 0.1845 and 0.25" in SOL
    # every row of s12 without momentum, with one curvature in the interval: trained where it trained, diverged where not
    bound = {int(r[0]): float(r[1]) for r in rows}
    for lam in (0.19, 0.2, 0.24):
        for rate, largest in ((4.0, 1), (2.0, 2), (1.0, 4)):
            assert rate * lam < bound[largest] and rate * lam > bound[2 * largest]


@pytest.mark.reference
def test_exercise_7():
    text = script("hogwild_dense.py")
    found = [(float(v), float(t)) for v, t in re.findall(r"validation loss (\S+) in\s+(\S+) s", text)]
    (one_loss, one_t), (lock_loss, _), *free = found
    assert all(abs(v - one_loss) < 0.01 for v, _ in found)
    assert one_t / min(t for _, t in free) < 1.5  # far from the sparse problem's two-fold speedup
    assert round(1.66 / 1.61 - 1, 2) == 0.03 and round(1.66 / 1.58 - 1, 2) == 0.05 and "3 to 5\\,\\% in this run" in SOL


def test_exercise_8():
    text = script("backup_workers.py")
    steps = [float(v) for v in re.findall(r"mean step (\S+) ", text)]
    rates = [float(v) for v in re.findall(r"machine (\S+)$", text, re.M)]
    assert steps == [2.465, 1.484, 1.282, 1.177] and rates == [0.406, 0.634, 0.693, 0.679]
    assert round(1 - 0.98**16, 2) == 0.28 and round(0.693 / 0.406 - 1, 2) == 0.71 and 2 / 16 == 0.125
    assert "71\\,\\% gain for 12.5\\,\\% more machines" in SOL


@pytest.mark.reference
def test_problem():
    text = script("break_even.py")
    for line in ("top 1 % + feedback  1.00               620    1.07   0.040     7.38                   27.9",
                 "8 bits + feedback   1.00               320    0.07   0.500     6.18                 always",
                 "sign + feedback     0.25               950    2.17   0.063     7.51                   11.3",
                 "local SGD, H = 8       5.0/   5.1     5.2/   6.8     7.8/  11.2    33.3/  52.2"):
        assert line in text
    k = 620 / 300
    assert round(224_256 - k * 8_952) == 205_755 and round((224_256 - k * 8_952) / (k * 7.38e-3 - 7.87e-3) / 1e6, 1) == 27.9
    assert round(4.93 + 0.2 * 224_256 / 1e3, 1) == 49.8 and "4.93 + 44.9 = 49.8" in SOL
    assert round(224_256 / 50e9 * 1e6, 1) == 4.5 and round((7.87 + 0.0045) / 7.38 - 1, 3) == 0.067
    assert round(1.07 / 0.067) == 16 and "sixteen times too large" in SOL
    assert round(10 / 300, 2) == 0.03 and round(5.273 - 4.319, 2) == 0.95 and round(4.673 - 4.319, 2) == 0.35
