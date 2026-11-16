"""Weekend problem: every beta with both priors through the full acceptance test, and the bits it spends."""
import math

import _path  # noqa: F401
from lab.genzoo import fashion_vae
from s01_acceptance import data, verdict
from s03_train import rate_distortion
from s04_beta_grid import BETAS
from s09_tradeoff import scores

train, test, reference = data()
for beta in BETAS:
    rate, _ = rate_distortion(fashion_vae(beta), test)
    for prior, s in scores(beta, train, test, reference).items():
        line, passed = verdict(s)
        print(f"beta {beta:4.2f}, {prior:7s} ({rate / math.log(2):5.1f} bits):"
              f" {'ACCEPT' if passed else 'REJECT'}\n  {line}")
