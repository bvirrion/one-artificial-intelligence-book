import random

from lab.nas import space, trained

cfgs = space()
picks = random.Random(5).sample(cfgs, 10)
results = trained(picks, budget=1.0)  # about 13 s each on one core the first time; cached after
print("  d  heads  layers  ff  parameters  steps  val loss")
for cfg, r in sorted(zip(picks, results, strict=True), key=lambda pair: pair[1]["loss"]):
    print(f"{cfg.d:3}  {cfg.heads:5}  {cfg.layers:6}  {cfg.ff_mult:2}  {r['params']:10,}  {r['steps']:5}  "
          f"{r['loss']:.4f}")
