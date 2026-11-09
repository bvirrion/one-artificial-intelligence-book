"""Exercise 7: keep every trace slower than a threshold, plus one in N of the rest as a baseline. The traces kept an
hour, and what each worker must buffer to decide after the step: the spans of one step, about 5 x 125 bytes."""
STEPS, WORKERS, SPAN = round(3600 / 0.21), 1000, 125
for slow_share, n in ((0.0001, 1000), (0.001, 1000), (0.01, 1000), (0.01, 10_000)):
    kept = STEPS * WORKERS * (slow_share + (1 - slow_share) / n)
    print(f"slow share {slow_share:6.4f}, baseline 1 in {n:6,}: {kept:9,.0f} traces an hour, "
          f"{kept * 5 * SPAN / 1e6:7.1f} MB; buffer per worker {5 * SPAN} bytes")
