from digits import CONTROL, RECIPE, acc, runs, same
from lab.evalstats import mean_ci, paired_diff

seeds = same(20)
new = [acc(b) for b in runs(RECIPE, seeds)]
old = [acc(b) for b in runs(CONTROL, seeds)]
print("task      digits, 300 validation images; seeds 0-19, init = order = seed")
for name, x in (("recipe", new), ("control", old)):
    iv = mean_ci(x)
    print(f"{name:<9} {100 * iv.estimate:.2f} [{100 * iv.low:.2f}, {100 * iv.high:.2f}] "
          f"over the seeds")
    print("  right   " + " ".join(f"{round(300 * a)}" for a in x))
d = paired_diff(new, old).interval
print(f"warm-up   {100 * d.estimate:+.2f} [{100 * d.low:+.2f}, {100 * d.high:+.2f}] points, "
      f"paired over the 20 seeds")
print("not in    the noise of drawing these 300 images from all digits (s04)")
