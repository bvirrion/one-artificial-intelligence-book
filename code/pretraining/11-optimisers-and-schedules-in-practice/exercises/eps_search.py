"""Exercise 6: Adam's epsilon, the hyperparameter Choi et al. found worth tuning, at the recipe's peak, one seed."""
from _step import run

ns = run("s06_betas.py", stop="ARMS = {")  # the harness only
for eps in (1e-8, 1e-6, 1e-4, 1e-2):
    print(f"eps {eps:.0e}: held-out {ns['run']({'eps': eps}, 1):.4f}")
