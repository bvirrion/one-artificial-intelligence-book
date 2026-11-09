from lab.base_model import TIERS, _stem, recipe_lr
from lab.runcache import cache_dir

cfg, recipe = TIERS["base"]
print(recipe)
for step in (0, 274, 549, 550, 2750, 5500, 8250, 10999):
    print(f"  learning rate at step {step:5d}: {recipe_lr(recipe, step):.6f}")
log = (cache_dir() / f"{_stem('base')}.log").read_text(encoding="utf8").splitlines()
norms = [float(line.split()[-1]) for line in log if line.startswith("step")]
clipped = sum(norm > recipe.clip for norm in norms)
print(f"gradient norm before the clip, every 100th step: {len(norms)} logged, {clipped} above {recipe.clip}")
print(f"  first {norms[0]:.3f}, median {sorted(norms)[len(norms) // 2]:.3f}, largest after step 0 {max(norms[1:]):.3f}")
