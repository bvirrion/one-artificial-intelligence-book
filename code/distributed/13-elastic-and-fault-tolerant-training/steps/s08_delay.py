"""Simulated: how long a watchdog takes to notice a frozen worker, and how often it stops a healthy one."""
import numpy as np

rng = np.random.default_rng(0)
STEPS = 30 * 24 * 3600  # a month of one-second steps
SAVE_EVERY, SAVE_TIME = 1_000, 40.0  # a checkpoint every 1,000 steps stalls the loop for 40 s
STALL_P, STALL_MIN, STALL_TAIL = 1e-3, 5.0, 1.5  # one step in 1,000 waits on data: Pareto, at least 5 s
POLL = 1.0  # the watchdog reads the beats once a second
RESTART, HANGS = 900.0, 20  # a restart costs the job 15 minutes; 20 real freezes a month

steps = rng.lognormal(0.0, 0.05, STEPS)  # healthy steps: one second, give or take 5 %
steps[SAVE_EVERY - 1::SAVE_EVERY] += SAVE_TIME
stalled = rng.random(STEPS) < STALL_P
steps[stalled] += STALL_MIN * (1 + rng.pareto(STALL_TAIL, stalled.sum()))
print(f"healthy steps: median {np.median(steps):.2f} s, longest {steps.max():,.0f} s")

print(f"{'limit':>7} {'false alarms':>13} {'delay to notice':>16} {'hours lost a month':>19}")
for limit in (5, 10, 30, 60, 120, 300, 600, 1200, 1800):
    alarms = int((steps > limit).sum())  # a healthy step longer than the limit stops the job
    delay = (limit + POLL * rng.random(10_000)).mean()  # a freeze is noticed at the first read after the limit
    lost = (alarms * RESTART + HANGS * (delay + RESTART)) / 3600
    print(f"{limit:>6}s {alarms:>13,} {delay:>15.1f}s {lost:>19.1f}")
