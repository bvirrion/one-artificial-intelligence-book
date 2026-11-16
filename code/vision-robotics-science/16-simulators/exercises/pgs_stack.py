"""Exercise 6: projected Gauss-Seidel on a stack of three 1 kg blocks resting on the floor,
1 ms steps. Each contact's normal impulse is solved in turn, bottom to top, and clipped to
be non-negative; the sweep repeats. The approach speed left after 1, 3, 10 and 30 sweeps,
and the impulses against the exact ones (3, 2 and 1 times m g dt)."""
import numpy as np

G, DT, N = 9.81, 1e-3, 3


def solve(sweeps):
    v = np.full(N, -G * DT)                 # every block falls freely for one step
    impulse = np.zeros(N)                   # contact i is under block i (0 is the floor)
    for _ in range(sweeps):
        for i in range(N):
            below = v[i - 1] if i > 0 else 0.0
            gap_speed = v[i] - below        # negative: approaching
            mass = 1.0 if i == 0 else 0.5   # effective mass of the pair (1 / (1/m + 1/m))
            new = max(0.0, impulse[i] - mass * gap_speed)
            delta, impulse[i] = new - impulse[i], new
            v[i] += delta
            if i > 0:
                v[i - 1] -= delta
    worst = max(-(v[i] - (v[i - 1] if i > 0 else 0.0)) for i in range(N))
    return worst, impulse / (G * DT)


for sweeps in (1, 3, 10, 30):
    worst, ratios = solve(sweeps)
    shares = ", ".join(f"{r:.3f}" for r in ratios)
    print(f"{sweeps:2d} sweeps: worst approach {worst * 1000:7.4f} mm/s; "
          f"impulses / (m g dt) {shares}")
