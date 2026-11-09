import torch
from lab.sft import cached

# lab.rm_trials.ensemble_trial: five reward models on ch. 6's pairs, seeds apart; later-policy
# pairs; cached.
r = cached("lab.rm_trials:ensemble_trial", seed=2)
spread, margin, wrong = torch.tensor(r["spread"]), torch.tensor(r["margin"]), torch.tensor(r["wrong"])
print("each member's accuracy on later-policy pairs:",
      " ".join(f"{a:.3f}" for a in r["member_accuracy"]))
print(f"the ensemble's mean: {1 - wrong.float().mean():.3f}")
print("disagreement fifth   spread from - to   mean margin   error rate")
for k, idx in enumerate(spread.argsort().chunk(5)):
    print(f"{k + 1:19d}   {spread[idx].min():6.2f} - {spread[idx].max():5.2f}   "
          f"{margin[idx].mean():11.2f}"
          f"   {wrong[idx].float().mean():10.3f}")
print("margin fifth         margin from - to   mean spread   error rate")
for k, idx in enumerate(margin.argsort().chunk(5)):
    print(f"{k + 1:19d}   {margin[idx].min():6.2f} - {margin[idx].max():5.2f}   "
          f"{spread[idx].mean():11.2f}"
          f"   {wrong[idx].float().mean():10.3f}")
# members disagree by more than the ensemble's margin
low = spread / margin.clamp_min(1e-6) > 1
print(f"pairs whose spread exceeds their margin: {int(low.sum())}, error rate "
      f"{wrong[low].float().mean():.3f};"
      f" the rest: {wrong[~low].float().mean():.3f}")
