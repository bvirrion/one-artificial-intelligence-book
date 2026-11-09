"""Weekend problem: the telemetry budget of a fleet, and the sampling budget that still catches one bad worker."""
import math

W, M, F, B = 1000, 30, 0.1, 16  # workers, metrics per worker, points per second per metric, bytes per point
print(f"metrics: {W * M} series, {W * M * F * B * 86400 / 1e9:.1f} GB a day")
STEPS = 3600 / 0.21  # steps an hour
for share in (0.01, 0.001):
    for hours, chance in ((1, 0.95), (24, 0.95)):
        n = share * STEPS * hours / -math.log(1 - chance)  # the largest N with 1 - exp(-share * steps / N) >= chance
        kept = W * STEPS / n
        print(f"bad share {share:5.3f}, {hours:2d} h, {chance:.2f}: keep 1 in {n:9,.0f} or more often; "
              f"{kept:9,.0f} traces an hour, {kept * 625 / 1e6:6.1f} MB")
