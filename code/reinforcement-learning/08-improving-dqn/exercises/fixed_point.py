"""The values n-step targets settle on, with no correction, in the row of s10.
Greedy goes right; each move continues with chance keep = 1 - epsilon/2 and ends with nothing otherwise."""
N, GAMMA, EPSILON = 6, 0.9, 0.3
KEEP = 1 - EPSILON / 2


def settle(n, sweeps=500):
    """Fixed point of Q(s, right) = E[n-step target]: the first action is right, the next n - 1 follow the behaviour,
    and the target bootstraps on max Q n cells ahead."""
    q = [0.0] * N
    for _ in range(sweeps):
        new = []
        for s in range(N):
            total, alive, cell = 0.0, 1.0, s
            for k in range(n):
                if k > 0:
                    alive *= KEEP
                if cell == N - 1:
                    total += alive * GAMMA**k
                    alive = 0.0
                    break
                cell += 1
            if alive > 0:
                total += alive * GAMMA**n * q[cell]
            new.append(total)
        q = new
    return q[0]


print(f"truth {GAMMA ** (N - 1):.3f}; the exploring policy's own value {GAMMA ** (N - 1) * KEEP ** (N - 1):.3f}")
for n in (1, 3, 10):
    print(f"n = {n:2d}: settles at {settle(n):.3f}")
