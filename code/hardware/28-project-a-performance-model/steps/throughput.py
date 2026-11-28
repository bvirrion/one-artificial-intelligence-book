"""The project's performance model, on lab.perfmodel: compute at a share f of the peak, the
pipeline's bubble, tensor-parallel all-reduces on the critical path, and the data-parallel
all-reduce of the gradients, overlapped with compute by a fraction o. f and o are the only
parameters the development set may set; everything else is published or stated."""
from lab.perfmodel import Hardware, megatron_flops, overlapped, ring_all_reduce

PARTS = {"A100": Hardware("A100", 312e12, 2.039e12),  # F4, F5: dense bf16, HBM
         "H100": Hardware("H100", 989.5e12, 3.35e12)}
NVLINK = {"A100": 300e9, "H100": 450e9}  # F4, F5: each direction, half the quoted total
NETWORK = {"A100": 200e9 / 8, "H100": 400e9 / 8}  # F2, F3: one NIC a GPU, bytes a second
ALPHA_NVLINK, ALPHA_NET = 5e-6, 10e-6  # stated, not published: the latency of one step


def flops(x):
    """FLOPs of one iteration as the paper counts them: Narayanan's eq. (3), less the
    recomputation forward pass when the paper does not recompute."""
    return megatron_flops(x.B, x.s, x.layers, x.h, x.V) * (1 if x.recompute else 0.75)


def parts(x, f, comm=True, v=1):
    """Seconds of one iteration: compute with its bubble, tensor-parallel, data-parallel.
    v > 1: an interleaved schedule, v model chunks a GPU, divides the bubble by v."""
    hw = PARTS[x.part]
    m = x.B // x.d  # microbatches a pipeline, one sequence each (assumed)
    compute = flops(x) / (x.n * f * hw.peak_flops) * (1 + (x.p - 1) / (v * m))
    if not comm:
        return compute, 0.0, 0.0
    calls = (6 if x.recompute else 4) * m * x.layers // x.p  # 2 forward, 2 backward a layer
    tp = calls * ring_all_reduce(2 * x.s // x.cp * x.h, x.t, ALPHA_NVLINK, NVLINK[x.part])
    grads = 2 * 12 * x.layers * x.h**2 / (x.t * x.p)  # bf16 gradients of one GPU's share
    return compute, tp, ring_all_reduce(grads, x.d * x.cp, ALPHA_NET, NETWORK[x.part])


def predict(x, f, o, comm=True, v=1):
    """Predicted TFLOP/s a GPU, counted as the paper counts them."""
    compute, tp, dp = parts(x, f, comm, v)
    return flops(x) / (x.n * overlapped(compute + tp, dp, o)) / 1e12


def error(x, f, o, comm=True, v=1):
    return predict(x, f, o, comm, v) / x.X - 1
