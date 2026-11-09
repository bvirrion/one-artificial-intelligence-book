from s03_network import CHECKS
from s04_squared import WIDTHS, mean_sd, sweep

tables = {step: sweep(at=step) for step in CHECKS}
print("mean of 5 seeds, test error / training error, after this many steps")
print("width" + "".join(f"{step:12,d}" for step in CHECKS))
for w in WIDTHS:
    means = [(mean_sd(tables[s][w], "test_error")[0],
              mean_sd(tables[s][w], "train_error")[0])
             for s in CHECKS]
    cells = [f"{test:.3f}/{train:.3f}" for test, train in means]
    print(f"{w:5d}" + "".join(f"{c:>12}" for c in cells))
for step in CHECKS:
    wide = {w: mean_sd(tables[step][w], "test_error")[0] for w in WIDTHS if w >= 30}
    worst = max(wide, key=wide.get)
    train = mean_sd(tables[step][worst], "train_error")[0]
    print(f"after {step:5,d} steps, the largest from width 30 up: width {worst:3d}, "
          f"{wide[worst]:.3f} (training error {train:.3f})")
