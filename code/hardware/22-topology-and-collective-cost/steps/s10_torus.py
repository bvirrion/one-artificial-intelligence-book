"""A 4 x 4 x 4 torus of 64 chips, 100 GB/s per link each way, alpha 5 us per message: a ring
all-reduce of all 64 in index order, against an all-reduce by dimensions (reduce-scatter
along x, then y, then z, and all-gather back), with each ring one-way and with each ring
split into two halves that travel in opposite directions."""
from lab.netsim import Flow, run_phases
from topo import torus

DIMS, B, ALPHA = (4, 4, 4), 100e9, 5e-6
net = torus(DIMS, B)
for name in net.overhead:
    net.overhead[name] = ALPHA
P = 64


def neighbour(i, axis, step):
    stride = 4**axis
    x = (i // stride) % 4
    return i + ((x + step) % 4 - x) * stride


def by_dimensions(n, both_ways):
    """Steps of reduce-scatter along x, y, z, then all-gather along z, y, x: 18 steps."""
    phases, size = [], n
    for axis in (0, 1, 2):
        size /= 4
        phases += [(axis, size)] * 3
    phases += phases[::-1]
    out = []
    for axis, size in phases:
        if both_ways:
            out.append([Flow(f"h{i}", f"h{neighbour(i, axis, s)}", size / 2)
                        for i in range(P) for s in (1, -1)])
        else:
            out.append([Flow(f"h{i}", f"h{neighbour(i, axis, 1)}", size) for i in range(P)])
    return run_phases(net, out)[0]


def flat_ring(n):
    step, _ = run_phases(net, [[Flow(f"h{i}", f"h{(i + 1) % P}", n / P) for i in range(P)]])
    return 2 * (P - 1) * step


print(f"{'bytes':>13s} {'flat ring ms':>13s} {'by dimensions':>14s} {'both ways':>10s}")
for n in (4096, 2**30):
    print(f"{n:13,d} {1e3 * flat_ring(n):13.3f} {1e3 * by_dimensions(n, False):14.3f} "
          f"{1e3 * by_dimensions(n, True):10.3f}")
