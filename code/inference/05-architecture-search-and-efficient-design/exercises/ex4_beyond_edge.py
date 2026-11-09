"""Exercise 4: shapes beyond the edge of the grid, smaller than its smallest, trained on the same budget."""
from lab.gpt import GPTConfig
from lab.nas import BLOCK, trained

beyond = [GPTConfig(528, d, 2, 1, BLOCK, m) for d, m in ((32, 1), (32, 2), (48, 1), (48, 2), (64, 1), (96, 1))]
print("  d  ff  parameters  steps  val loss   (one block, 2 heads; the grid's best is 3.4413)")
for cfg, r in zip(beyond, trained(beyond, budget=1.0), strict=True):
    print(f"{cfg.d:3}  {cfg.ff_mult:2}  {r['params']:10,}  {r['steps']:5}  {r['loss']:.4f}")
