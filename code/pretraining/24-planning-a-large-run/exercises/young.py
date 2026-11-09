import math

import numpy as np
from lab.runplan import finish_time
from sheets import month

kept = month(save=300.0, interval=month().interval)  # a 5-minute save at the interval planned for a 1-minute one
moved = month(save=300.0)
for name, p in (("54-minute interval kept", kept), ("Young's interval for 300 s", moved)):
    days = finish_time(p) / 86400
    print(f"{name}: every {p.interval / 60:.0f} min, overhead {p.seconds / p.lines['updates'] - 1:.2%}, "
          f"P90 {np.quantile(days, 0.9):.2f} days")
print(f"sqrt(5) = {math.sqrt(5):.3f}")
