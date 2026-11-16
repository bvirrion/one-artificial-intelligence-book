"""Growing: every 100 steps until half-way, clone the small splats whose screen position
had a large mean gradient and split the large ones."""
from splats import fitted

model = fitted(init="surface", n=500, densify=True)
print("step  cloned  split  pruned  splats")
for step, cloned, split, pruned, count in model.events:
    print(f"{step:4d}  {cloned:6d}  {split:5d}  {pruned:6d}  {count:6d}")
plain = fitted(init="surface", n=500)
print(f"held-out PSNR: {plain.history[-1][2]:.1f} dB with 500 splats, "
      f"{model.history[-1][2]:.1f} dB with {len(model.means)}")
print(f"fitted in {plain.seconds / 60:.1f} and {model.seconds / 60:.1f} min")
