"""A ninth mutant: replace the add in pick by an assignment. What fires?"""
import importlib.util
from pathlib import Path

import numpy as np
import torch

spec = importlib.util.spec_from_file_location("mutants", Path(__file__).resolve().parents[1] / "steps/s15_mutants.py")
mu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mu)

m = mu.build("np.add.at(out, (rows, cols), g)", "out[rows, cols] = g")
print("tests that fire:", [t.__name__ for t in mu.TESTS if mu.fires(m, t)])


def repeated_rows(m):
    a0 = np.random.default_rng(0).normal(size=(3, 2))
    rows, cols = np.array([0, 0, 1]), np.array([1, 1, 0])
    a, t = m.Tensor(a0), torch.tensor(a0, requires_grad=True)
    a.pick(rows, cols).sum().backward()
    t[rows, cols].sum().backward()
    return np.abs(a.grad - t.grad.numpy()).max() < 1e-10


print("the framework as written passes:", repeated_rows(mu.build()))
print("the new test fires on the mutant:", mu.fires(m, repeated_rows))
