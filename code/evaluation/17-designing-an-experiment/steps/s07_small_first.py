from lab.evalstats import paired_diff
from recipe import NEW, cost, runs

print(f"{'epochs':>6}{'steps':>7}{'control':>9}{'warm-up':>9}   warm-up - control, 10 seeds")
for epochs in (5, 10, 20, 40):
    cfg = {**NEW, "epochs": epochs}
    control = {**cfg, "warmup": 0}
    a, b = runs(cfg, range(10)), runs(control, range(10))
    iv = paired_diff(a, b).interval
    print(f"{epochs:>6}{cost(cfg):>7}{sum(b) / 10:>9.4f}{sum(a) / 10:>9.4f}   "
          f"{100 * iv.estimate:+.2f} [{100 * iv.low:+.2f}, {100 * iv.high:+.2f}] points")
