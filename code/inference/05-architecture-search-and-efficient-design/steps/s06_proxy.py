import random

from lab.nas import space, trained
from scipy.stats import kendalltau, spearmanr

cfgs = space()
picks = random.Random(5).sample(cfgs, 10)
results = trained(picks, budget=1.0)  # about 13 s each on one core the first time; cached after
short = trained(picks, budget=0.25)  # a quarter of the training, a quarter of the cost
order = sorted(range(10), key=lambda i: results[i]["loss"])
print("  d  layers  ff   full budget  rank   quarter  rank")
for i in order:
    rank_short = sorted(range(10), key=lambda j: short[j]["loss"]).index(i) + 1
    print(f"{picks[i].d:3}  {picks[i].layers:6}  {picks[i].ff_mult:2}  {results[i]['loss']:12.4f}  "
          f"{order.index(i) + 1:4}  {short[i]['loss']:8.4f}  {rank_short:4}")
full_losses, short_losses = [r["loss"] for r in results], [r["loss"] for r in short]
print(f"Spearman {spearmanr(full_losses, short_losses).statistic:.3f}, "
      f"Kendall {kendalltau(full_losses, short_losses).statistic:.3f}")
