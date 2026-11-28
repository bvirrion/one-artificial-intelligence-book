"""What chapter 4's simulator claims on any machine: it computes the product, counts one pass as M + 2n - 2
beats, pays padding as the text says, and refuses an accumulator that would wrap."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from systolic_array import SystolicArray  # noqa: E402


@pytest.mark.parametrize("shape", [(1, 1, 1), (4, 4, 4), (7, 9, 5), (20, 17, 33)])
def test_matmul_equals_numpy(shape):
    M, K, N = shape
    rng = np.random.default_rng(sum(shape))
    A, W = rng.standard_normal((M, K)), rng.standard_normal((K, N))
    assert np.allclose(SystolicArray(4).matmul(A, W), A @ W, rtol=1e-12, atol=1e-12)


def test_beats_and_utilisation():
    for M, n in ((1, 4), (4, 4), (400, 4), (64, 16)):
        array = SystolicArray(n)
        array.tile(np.ones((M, n)), np.ones((n, n)))
        assert array.counts.beats == M + 2 * n - 2
        assert array.counts.useful == M * n * n
        assert abs(array.counts.utilisation - M / (M + 2 * n - 2)) < 1e-12


def test_padding_and_double_buffer():
    array = SystolicArray(8)
    array.matmul(np.ones((4, 8)), np.ones((8, 9)), load_beats=0)
    assert array.counts.busy == 2 * 4 * 64 and array.counts.useful == 4 * 8 * 9
    waits, overlapped = SystolicArray(8), SystolicArray(8)
    waits.matmul(np.ones((10, 16)), np.ones((16, 16)), load_beats=20)
    overlapped.matmul(np.ones((10, 16)), np.ones((16, 16)), load_beats=20, double_buffer=True)
    c = 10 + 14
    assert waits.counts.beats == 4 * (c + 20) and overlapped.counts.beats == 20 + 3 * max(c, 20) + c


def test_integer_accumulators():
    A, W = np.full((2, 8), -128.0), np.full((8, 2), -128.0)
    assert np.array_equal(SystolicArray(8, acc_dtype=np.int32).matmul(A, W), A @ W)
    with pytest.raises(OverflowError, match="int16"):
        SystolicArray(8, acc_dtype=np.int16).matmul(A, W)
