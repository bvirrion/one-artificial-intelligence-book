"""Exercise 4: the strong error E|x_n - x(1)| of Euler-Maruyama on the same Brownian path, for
additive noise (OU, dx = -x dt + sqrt(2) dW) and multiplicative noise (geometric Brownian
motion, dx = x dW, exact solution x(0) exp(W(1) - 1/2))."""
import math

import torch

gen, paths, fine = torch.Generator().manual_seed(0), 20000, 1024
dw = torch.randn(paths, fine, generator=gen, dtype=torch.float64) * math.sqrt(1 / fine)
ou_exact = torch.ones(paths, dtype=torch.float64)  # the reference: a 1024-step scheme,
for j in range(fine):  # exact for the drift, on the same Brownian increments
    ou_exact = math.exp(-1 / fine) * ou_exact + math.sqrt(2) * dw[:, j]
gbm_exact = torch.exp(dw.sum(1) - 0.5)
prev = None
for n in (8, 16, 32, 64, 128):
    steps = dw.view(paths, n, fine // n).sum(2)
    ou, gbm = torch.ones(paths, dtype=torch.float64), torch.ones(paths, dtype=torch.float64)
    for j in range(n):
        ou, gbm = ou - ou / n + math.sqrt(2) * steps[:, j], gbm + gbm * steps[:, j]
    err = (float((ou - ou_exact).abs().mean()), float((gbm - gbm_exact).abs().mean()))
    orders = "" if prev is None else (f"; orders {math.log2(prev[0] / err[0]):.2f},"
                                      f" {math.log2(prev[1] / err[1]):.2f}")
    print(f"n {n:3d}: strong error, OU {err[0]:.4f}, geometric {err[1]:.4f}{orders}")
    prev = err
