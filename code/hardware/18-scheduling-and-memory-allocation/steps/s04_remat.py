"""A 16-block training step: peak live bytes and recomputed FLOPs, keeping every activation
and checkpointing segments of 1, 2, 4, 8 and 16 blocks."""
from chain import DOWN, UP, every, extra_flops, training_step
from liveness import peak

N = 16
STEP = N * 6 * UP                     # forward 2 products, backward 4, per block (UP = DOWN)
assert UP == DOWN


def report(label, segments):
    graph, order = training_step(N, segments)
    extra = extra_flops(graph)
    print(f"{label:22s} peak {peak(graph, order) / 2**20:5.2f} MiB, "
          f"recomputed {extra / 1e9:5.2f} GFLOP (+{100 * extra / STEP:4.1f} % of the step)")


report("keep everything", ())
for k in (1, 2, 4, 8, 16):
    report(f"segments of {k:2d} blocks", every(k, N))
