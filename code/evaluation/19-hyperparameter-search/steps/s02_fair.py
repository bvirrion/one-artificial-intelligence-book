from lab.evalstats import paired_diff
from search import BASE, final, pool, run

best_m = max(pool(method=True)[:60], key=final)
grid = [{**BASE, "lr": lr} for lr in (1e-3, 3e-3, 1e-2, 3e-2)]
best_4 = max(grid, key=final)
best_60 = max(pool(method=False)[:60], key=final)  # the baseline given the same budget
print(f"baseline, best of 60: {100 * final(best_60):.2f}; gain now "
      f"{100 * (final(best_m) - final(best_60)):+.2f} points")
seeds = range(1, 11)  # the winners rerun on seeds the search never saw
m = [run(best_m, s)["curve"][27] for s in seeds]
for name, b in (("best of 4", best_4), ("best of 60", best_60)):
    iv = paired_diff(m, [run(b, s)["curve"][27] for s in seeds]).interval
    print(f"method - baseline {name}, 10 new seeds: {100 * iv.estimate:+.2f} "
          f"[{100 * iv.low:+.2f}, {100 * iv.high:+.2f}] points")
print(f"test images, seed 0: method {100 * run(best_m)['test']:.2f}, "
      f"baseline best of 60 {100 * run(best_60)['test']:.2f}")
