"""Exercise 5: the same recipe trained four times longer. Plain and elicited scores per step."""
import _path  # noqa: F401
from proxies import STEPS, best_of, plain, policy

for sft in (100, 400):
    model = policy(seed=1, sft=sft)
    row = []
    for step in STEPS:
        p = sum(plain(model, step, 40, seed=3)) / 40
        e = sum(best_of(model, step, 40, 16, seed=5)[1]) / 40
        row.append(f"{step} {p:.3f}/{e:.3f}")
    print(f"{sft} updates (plain/16 attempts): " + "  ".join(row))
