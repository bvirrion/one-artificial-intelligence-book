"""Ch. 23's tests, for any function of (types, pos): rotate and move the molecules at random,
and compare.

    invariance_gap(f, types, pos) -> the largest |f(Rx + t) - f(x)|
    equivariance_gap(g, types, pos, moves_with=False) -> the largest |g(Rx + t) - R g(x)|
        (- t as well when moves_with, for updated positions), for a g with a vector per atom
    rotation_change(f, types, pos) -> the mean |f(Rx) - f(x)|: rotations only, no move
"""
import numpy as np
import torch
from mol3d import rotation


def _moves(trials, seed, shift=True):
    rng = np.random.default_rng(seed)
    for _ in range(trials):
        r = rotation(rng)
        t = rng.normal(0, 2, 3) if shift else np.zeros(3)
        yield r, torch.tensor(t, dtype=torch.float32)


def invariance_gap(f, types, pos, trials=4, seed=0):
    base, worst = f(types, pos), 0.0
    for r, t in _moves(trials, seed):
        worst = max(worst, float((f(types, pos @ r.T + t) - base).abs().max()))
    return worst


def equivariance_gap(g, types, pos, trials=4, seed=0, moves_with=False):
    base, worst = g(types, pos), 0.0
    for r, t in _moves(trials, seed):
        want = base @ r.T + (t if moves_with else 0)
        worst = max(worst, float((g(types, pos @ r.T + t) - want).abs().max()))
    return worst


def rotation_change(f, types, pos, trials=4, seed=0):
    base = f(types, pos)
    moves = _moves(trials, seed, shift=False)
    changes = [(f(types, pos @ r.T) - base).abs().mean() for r, _ in moves]
    return float(torch.stack(changes).mean())
