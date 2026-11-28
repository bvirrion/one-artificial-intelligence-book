"""A weight-stationary systolic array of n x n cells, simulated one beat at a time (chapter 4).

Cell (k, j) holds weight W[k, j]. Row m of A enters row k of the array at beat m + k, skewed,
and moves one cell right each beat; partial sums move one cell down. Output (m, j) leaves the
bottom of column j at beat m + (n - 1) + j. The simulator counts beats and MACs, never time."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Counts:
    beats: int = 0          # beats the array ran, weight loads included
    busy: int = 0           # cell-beats holding a row of A, padding included
    useful: int = 0         # cell-beats doing a MAC of the real product
    cells: int = 0

    @property
    def utilisation(self):  # useful MACs per cell per beat
        return self.useful / (self.cells * self.beats) if self.beats else 0.0


class SystolicArray:
    def __init__(self, n, acc_dtype=np.float64, trace=None):
        self.n, self.acc_dtype, self.trace = n, np.dtype(acc_dtype), trace
        self.counts = Counts(cells=n * n)

    def _check(self, p, t):   # an integer accumulator that would wrap is an error, not a value
        if self.acc_dtype.kind == "i":
            info = np.iinfo(self.acc_dtype)
            bad = np.argwhere((p > info.max) | (p < info.min))
            if bad.size:
                k, j = bad[0]
                raise OverflowError(f"partial sum {p[k, j]:.0f} overflows {self.acc_dtype} "
                                    f"at cell ({k}, {j}), beat {t}")

    def tile(self, A, W):
        """C = A @ W for A of M x K and W of K x N, with K, N <= n: one pass."""
        n, (M, K), N = self.n, A.shape, W.shape[1]
        w = np.zeros((n, n))
        w[:K, :N] = W                                          # pad the weights to the array
        x = np.zeros((M, n))
        x[:, :K] = A                                           # and the rows of A
        real = np.zeros((n, n), bool)
        real[:K, :N] = True                                    # the cells of the real product
        a, v = np.zeros((n, n)), np.zeros((n, n), bool)        # activations; is it a row of A?
        p, C = np.zeros((n, n), self.acc_dtype), np.zeros((M, N))
        beats = M + 2 * n - 2                                  # fill, M rows, drain
        for t in range(beats):
            a[:, 1:], v[:, 1:] = a[:, :-1].copy(), v[:, :-1].copy()   # activations move right
            m = t - np.arange(n)                                       # the row entering row k
            enter = (m >= 0) & (m < M)
            a[:, 0] = np.where(enter, x[np.clip(m, 0, M - 1), np.arange(n)], 0)
            v[:, 0] = enter
            q = np.vstack([np.zeros((1, n)), p[:-1]]) + a * w     # partial sums move down
            self._check(q, t)
            p = q.astype(self.acc_dtype)
            if self.trace is not None:
                self.trace.append(v.copy())
            self.counts.busy += int(v.sum())
            self.counts.useful += int((v & real).sum())
            out = t - (n - 1) - np.arange(N)                       # the row leaving column j
            ok = (out >= 0) & (out < M)
            C[out[ok], np.arange(N)[ok]] = p[n - 1, :N][ok]
        self.counts.beats += beats
        return C

    def matmul(self, A, W, load_beats=None, double_buffer=False):
        """A @ W in tiles of n x n weights. Loading a tile takes load_beats (default n, one row
        a beat); with double_buffer the next tile loads while this one computes."""
        n, load = self.n, self.n if load_beats is None else load_beats
        M, K = A.shape
        C = np.zeros((M, W.shape[1]))
        tiles = [(k, j) for j in range(0, W.shape[1], n) for k in range(0, K, n)]
        for i, (k, j) in enumerate(tiles):
            before = self.counts.beats
            C[:, j:j + n] += self.tile(A[:, k:k + n], W[k:k + n, j:j + n])
            compute = self.counts.beats - before
            if not double_buffer:
                self.counts.beats += load                  # the array waits for its weights
            elif i == 0:
                self.counts.beats += load                  # nothing to overlap the first load
            else:
                self.counts.beats += max(0, load - compute)
        return C
