"""Exercise 7: the ODE log-likelihood on the line with the exact score, against the truth, as
the number of Euler steps grows."""
import _path  # noqa: F401
import torch
from s04_fokker_planck import MIX
from s11_likelihood import mixture_score, ode_log_likelihood

x0 = MIX.sample(1000, torch.Generator().manual_seed(4)).double()
truth = MIX.log_density(x0)
for n in (10, 30, 100, 300, 1000, 3000):
    gap = ode_log_likelihood(x0, mixture_score(MIX), n).detach() - truth
    print(f"{n:5d} steps: mean gap {float(gap.mean()):+.4f},"
          f" median |gap| {float(gap.abs().median()):.4f}")
