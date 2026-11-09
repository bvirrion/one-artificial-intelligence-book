"""Exercise 2: a seventeenth worker joins the ring; and how even the ring is with 1, 10 and 100 points per worker."""
from _sim import routers

ns = routers()
Ring, point = ns["Ring"], ns["point"]
keys = [f"session {s}" for s in range(100_000)]
ring, bigger = Ring(range(16)), Ring(range(17))
moved = [k for k in keys if ring.owner(k) != bigger.owner(k)]
print(f"modulo 16 to 17: {sum(point(k) % 16 != point(k) % 17 for k in keys) / len(keys):.1%} of sessions move")
print(f"ring of 16 to 17: {len(moved) / len(keys):.1%} move, of which {sum(bigger.owner(k) == 16 for k in moved)}"
      f" of {len(moved)} to the new worker")
for copies in (1, 10, 100):
    r = Ring(range(16), copies)
    counts = [0] * 16
    for k in keys:
        counts[r.owner(k)] += 1
    mean = len(keys) / 16
    print(f"{copies:3} points a worker: busiest {max(counts) / mean:.2f} x mean,"
          f" quietest {min(counts) / mean:.2f} x mean")
