from statistics import mean, stdev

from recipe import NEW, OLD, runs

CONTROL = {**NEW, "warmup": 0}  # the new recipe with the one change under test undone
seeds = range(10)
acc = {"old": runs(OLD, seeds), "new": runs(NEW, seeds), "control": runs(CONTROL, seeds)}
for name, xs in acc.items():
    print(f"{name:<8} mean {mean(xs):.4f}  sd {stdev(xs):.4f}  over {len(xs)} seeds")
gain = mean(acc["new"]) - mean(acc["old"])
other = mean(acc["control"]) - mean(acc["old"])
print(f"new - old {100 * gain:+.2f} points; control - old {100 * other:+.2f} points: "
      f"{other / gain:.0%} of the gain without the warm-up")
