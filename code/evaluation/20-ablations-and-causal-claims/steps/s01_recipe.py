from statistics import mean

from ablate import BARE, PARTS, RECIPE, runs
from lab.evalstats import paired_diff

print("recipe:", ", ".join(PARTS), f"| {RECIPE['epochs']} epochs, lr {RECIPE['lr']}")
full, bare = runs(RECIPE), runs(BARE)  # seeds 0-9, validation accuracy in points
iv = paired_diff(full, bare).interval
print(f"full {mean(full):.2f}, bare {mean(bare):.2f}: gain {iv.estimate:+.2f} "
      f"[{iv.low:+.2f}, {iv.high:+.2f}] points, paired over 10 seeds")
