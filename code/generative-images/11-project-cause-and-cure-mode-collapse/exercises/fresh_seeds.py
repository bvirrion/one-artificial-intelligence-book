"""Exercise 4: the recipe of s10 (width 128, R1, batch 1024, 10,000 steps) on seeds 5 to 9,
which played no part in choosing it."""
import _path  # noqa: F401
from s01_acceptance import passes
from s03_collapse import score, train
from s10_acceptance_run import RECIPE

runs = [score(train(seed, **RECIPE["and R1, batch 1024"])) for seed in range(5, 10)]
print("seeds 5-9:", " ".join(f"{m}/{q:.3f}" for m, q in runs), "-> passes:", passes(runs))
