from statistics import mean

from ablate import PARTS, RECIPE, recipe, runs, tuned
from lab.evalstats import paired_diff

full = tuned(RECIPE)
base = runs(full)
print(f"full recipe, re-tuned: lr {full['lr']}, {mean(base):.2f}")
print(f"{'without':<10}{'lr':>7}{'accuracy':>10}{'drop':>8}  95% interval")
for part in PARTS:
    less = tuned(recipe(**{part: 0}, epochs=80 if part == "augment" else 40))
    r = runs(less)
    iv = paired_diff(base, r).interval
    print(f"{part:<10}{less['lr']:>7}{mean(r):>10.2f}{iv.estimate:>+8.2f}  "
          f"[{iv.low:+.2f}, {iv.high:+.2f}]")
print("each row: 5 learning rates x 3 tuning seeds; without shifts at equal steps, 80 epochs")
