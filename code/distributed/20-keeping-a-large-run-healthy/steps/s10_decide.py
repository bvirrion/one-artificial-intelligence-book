"""Simulated: a loss spike at 03:10. It is real with probability p, and a real one is confirmed only after `delay`
more hours. Expected hours lost if we continue, roll back now, or stop to look, by formula and by drawing spikes."""
import numpy as np

T, R, DELAY, LOOK = 3.0, 0.5, 6.0, 1.0  # hours since the known good; to restart; to confirm a real spike; to look


def costs(p, t=T, r=R, delay=DELAY, look=LOOK):
    return {"continue": p * (t + delay + r), "roll back": t + r, "stop and look": look + p * (t + r)}


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    print(f"rollback rule: roll back if p > (T + R) / (T + R + delay) = {(T + R) / (T + R + DELAY):.3f}")
    print(f"{'p':>4} {'continue':>9} {'roll back':>10} {'stop and look':>14}   best        drawn (continue)")
    for p in (0.1, 0.3, 0.5, 0.7, 0.9):
        c = costs(p)
        real = rng.random(100_000) < p  # 100,000 spikes, each real or not
        drawn = np.where(real, T + DELAY + R, 0.0).mean()
        row = f"{p:4.1f} {c['continue']:9.2f} {c['roll back']:10.2f} {c['stop and look']:14.2f}"
        print(f"{row}   {min(c, key=c.get):13} {drawn:.2f}")
