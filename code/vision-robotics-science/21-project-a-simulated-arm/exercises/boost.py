"""Exercise 2: the controller's integral action on one start with half as much friction
again: when the push stalls, how large the boost grows, and how long the stall lasts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import cell  # noqa: E402
from controller import Controller  # noqa: E402

c, ctl = cell.Cell(cell.Start(1000), mu=1.5), Controller(1)
stalled, peak = 0, 0.0
for _ in range(cell.STEPS):
    s = c.state()
    c.act(ctl.act(s[None])[0])
    if ctl.engaged[0] and ctl.boost[0] > 0.01:
        stalled += 1
    peak = max(peak, float(ctl.boost[0]))
print(f"decisions with a boost above 0.01 m/s: {stalled}; largest boost {peak:.3f} m/s")
print(f"final distance {c.error() * 1000:.1f} mm, success {c.success()}")
print(f"the boost's force at the gain of 15 N per m/s: {15 * peak:.2f} N")
