"""Exercise: the per-tick error behind a published table of clock inaccuracy."""
chopped = int(0.1 * 2**23) / 2**23
per_tick = 0.1 - chopped
print("chopped 0.1:", chopped, "per tick:", per_tick)
for hours in (1, 8, 20, 48, 72, 100):
    print(hours, "h:", round(hours * 36000 * per_tick, 4))
print("table per tick:", 0.3433 / 3_600_000, "speed m/s:", 687 / 0.3433)
