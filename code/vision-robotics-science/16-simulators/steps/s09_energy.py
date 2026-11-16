"""Energy: the ball of s03 with a damped floor (k = 10,000 N/m, c = 20 N s/m), which
should lose about half its height at every bounce. Its first four bounce heights at four
steps; the spring alone would be stable up to 2 sqrt(m / k) = 20 ms."""
from s01_drop import drop


def tops(heights):
    """Heights of the local maxima above the floor, in order."""
    mid = heights[1:-1]
    return mid[(mid > heights[:-2]) & (mid >= heights[2:]) & (mid > 0)]


for dt in (1e-3, 1e-2, 1.5e-2, 1.9e-2):
    first = tops(drop(1e4, c=20.0, dt=dt, seconds=10.0))[:4]
    heights = ", ".join(f"{h:.2f}" for h in first)
    print(f"step {dt * 1000:4.1f} ms: bounce heights {heights} m")
