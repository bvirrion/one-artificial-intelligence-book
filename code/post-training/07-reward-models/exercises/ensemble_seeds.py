"""Exercise 5: the ensemble of s14 on seeds 1 and 3 as well: the ensemble's accuracy, and the error rate by fifth of
disagreement and of margin."""
import torch
from lab.sft import cached

for seed in (1, 2, 3):
    r = cached("lab.rm_trials:ensemble_trial", seed=seed)  # five fits, about two minutes, cached
    spread, margin, wrong = torch.tensor(r["spread"]), torch.tensor(r["margin"]), torch.tensor(r["wrong"])
    by_spread = [wrong[i].float().mean().item() for i in spread.argsort().chunk(5)]
    by_margin = [wrong[i].float().mean().item() for i in margin.argsort().chunk(5)]
    print(f"seed {seed}: members " + " ".join(f"{a:.3f}" for a in r["member_accuracy"])
          + f"; ensemble {1 - wrong.float().mean():.3f}")
    print("  error by disagreement fifth " + " ".join(f"{e:.3f}" for e in by_spread)
          + "; by margin fifth " + " ".join(f"{e:.3f}" for e in by_margin))
