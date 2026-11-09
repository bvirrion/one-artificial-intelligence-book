"""The acceptance test against PyTorch in float32: what tolerance passes, and which mutants then hide."""
import numpy as np
from twin_steps import load

single = load("s06_same_init")
double = load("s09_acceptance", until="\nRULES = ")
reference = single["torch_run"](0)[0]
Adam = double["Adam"]
RULES = {"as written": Adam, "eps 2e-8": lambda p: Adam(p, eps=2e-8),
         "eps 1e-7": lambda p: Adam(p, eps=1e-7), "beta2 0.998": lambda p: Adam(p, betas=(0.9, 0.998)),
         "eps inside the root": double["EpsInside"], "beta2 0.99": lambda p: Adam(p, betas=(0.9, 0.99))}
for name, make in RULES.items():
    gap = np.abs(double["micro_run"](0, make)[0] / reference - 1).max()
    print(f"{name:20s} largest relative gap from PyTorch in float32 {gap:.1e}")
