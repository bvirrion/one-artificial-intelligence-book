"""Kernels for lab.gpusim used by Book 21, chapter 12: a naive and two tiled transposes, and three ways to sum an
array. gpusim counts memory requests and sectors, never time."""
import numpy as np
from lab.gpusim import Device


def transpose_naive(t, src, dst, n):
    x = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    y = t.blockIdx.y * t.blockDim.y + t.threadIdx.y
    dst[x, y] = src[y, x]


def _tiled(t, src, dst, n, pad):
    tile = t.shared("tile", (32, 32 + pad))
    tx, ty = t.threadIdx.x, t.threadIdx.y
    bx, by = t.blockIdx.x * 32, t.blockIdx.y * 32
    tile[ty, tx] = src[by + ty, bx + tx]
    yield t.syncthreads()
    dst[bx + ty, by + tx] = tile[tx, ty]


def transpose_tiled(t, src, dst, n):
    yield from _tiled(t, src, dst, n, 0)


def transpose_padded(t, src, dst, n):
    yield from _tiled(t, src, dst, n, 1)


def run_transpose(kernel, n=64):
    dev = Device()
    a = np.arange(n * n, dtype=np.float32).reshape(n, n)
    src, dst = dev.array(a), dev.zeros((n, n))
    c = dev.launch(kernel, (n // 32, n // 32), (32, 32), src, dst, n)
    assert np.array_equal(dev.to_host(dst), a.T)
    return c


def sum_atomic(t, x, out, n):
    i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    if i < n:
        t.atomic_add(out, 0, x[i])


def sum_warp(t, x, out, n):
    i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    v = x[i] if i < n else 0.0
    for d in (16, 8, 4, 2, 1):
        v = v + (yield t.shfl_down(v, d))
    if t.lane == 0:
        t.atomic_add(out, 0, v)


def sum_block(t, x, out, n):
    part = t.shared("part", (t.blockDim.x // 32,))
    i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    v = x[i] if i < n else 0.0
    for d in (16, 8, 4, 2, 1):
        v = v + (yield t.shfl_down(v, d))
    if t.lane == 0:
        part[t.warp] = v
    yield t.syncthreads()
    if t.threadIdx.x == 0:
        s = 0.0
        for w in range(t.blockDim.x // 32):
            s = s + part[w]
        t.atomic_add(out, 0, s)


def run_sum(kernel, n=4096, block=256):
    dev = Device()
    x = dev.array(np.ones(n, dtype=np.float32))
    out = dev.zeros(1)
    c = dev.launch(kernel, n // block, block, x, out, n)
    assert dev.to_host(out)[0] == n
    return c
