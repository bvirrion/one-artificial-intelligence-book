"""Weekend problem: rollback or ride it out. The rule's threshold, what an hour of detection delay costs, and the
interval between known-good checkpoints that balances checking against rolling back."""
import math

R, T = 0.5, 3.0
print("Part I: roll back if p > (T + R) / (T + R + delay)")
for delay in (2, 6, 12):
    print(f"  T = {T} h, R = {R} h, delay {delay:2} h: threshold {(T + R) / (T + R + delay):.3f}")
print("Part II: expected hours lost at p = 0.3, riding out, against the delay")
for delay in (2, 6, 12):
    print(f"  delay {delay:2} h: ride out {0.3 * (T + R + delay):.2f} h, roll back {T + R:.2f} h")
print("Part III: a known good every K hours; a check of v hours each time; n real spikes in a run of L hours")
v, n, run_hours = 1 / 6, 10, 60 * 24
best = math.sqrt(2 * v * run_hours / n)
for k in (2.0, best, 24.0):
    print(f"  K = {k:5.2f} h: checks {v * run_hours / k:5.1f} h, rollbacks {n * (k / 2 + R):5.1f} h,",
          f"total {v * run_hours / k + n * (k / 2 + R):5.1f} h")
