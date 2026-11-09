import numpy as np
from lab.runplan import finish_time
from sheets import month

print(f"{'days of updates':>16s}{'P90 - mean, exact':>19s}{'P90 - mean, 3 %':>17s}{'failures':>10s}")
for days in (15, 30, 60, 120):
    gaps = []
    for sd in (0.0, 0.03):
        drawn = finish_time(month(days=days, rate_sd=sd)) / 86400
        gaps.append(np.quantile(drawn, 0.9) - drawn.mean())
    print(f"{days:16d}{gaps[0]:19.3f}{gaps[1]:17.3f}{days * 86400 / (50_000 / 2048 * 3600):10.1f}")
