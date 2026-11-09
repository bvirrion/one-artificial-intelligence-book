import numpy as np
from lab.runplan import finish_time
from sheets import large

print("updates over the median wall time, by save (rows, seconds) and restart (columns, minutes)")
restarts = (1, 3, 5, 10)
print(f"{'':>8s}" + "".join(f"{r:>8d}" for r in restarts))
for save in (5, 10, 20, 30, 60):
    row = []
    for r in restarts:
        p = large(save=float(save), restart=60.0 * r)
        row.append(p.lines["updates"] / np.median(finish_time(p, n=2000)))
    print(f"{save:8d}" + "".join(f"{x:8.1%}" for x in row))
