"""Exercise 3: the attack's AUC and its rate at 0.1 % false positives, for each of the three seeds."""
import _path  # noqa: F401
from project import SEEDS, SIGMAS, scores, summary

for sigma in SIGMAS:
    runs = [summary(scores(sigma, seed)) for seed in SEEDS]
    auc = "  ".join(f"{r['auc']:.3f}" for r in runs)
    tpr = "  ".join(f"{r['tpr']:.1%}" for r in runs)
    print(f"noise {sigma:>3}: AUC {auc}   at 0.1%: {tpr}")
