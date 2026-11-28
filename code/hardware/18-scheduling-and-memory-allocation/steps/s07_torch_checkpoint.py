"""torch.utils.checkpoint on a 16-block MLP on the CPU: the peak bytes of a training step,
from the profiler's allocation events, and the time a step takes, on the laptop."""
import torch
from chain import every
from lab.timing import interleave, quiet_stderr
from torch import nn
from torch.profiler import ProfilerActivity, profile
from torch.utils.checkpoint import checkpoint

N = 16
torch.manual_seed(0)
blocks = nn.ModuleList(nn.Sequential(nn.Linear(256, 1024), nn.GELU(), nn.Linear(1024, 256))
                       for _ in range(N))
x = torch.randn(512, 256)


def train_step(segments):
    first = {s: e for s, e in segments}
    h, i = x, 1
    while i <= N:
        if i in first:                                 # blocks i to first[i], checkpointed
            seg = nn.Sequential(*blocks[i - 1:first[i]])
            h, i = checkpoint(seg, h, use_reentrant=False), first[i] + 1
        else:
            h, i = blocks[i - 1](h), i + 1
    h.square().mean().backward()


def peak_bytes(segments):
    """Add up, in time order, the bytes each operator allocated less those it freed (its own,
    not its callees'), and the frees outside operators; keep the highest total."""
    blocks.zero_grad(set_to_none=True)                 # the step allocates its gradients
    prof = profile(activities=[ProfilerActivity.CPU], profile_memory=True)
    with quiet_stderr():
        prof.__enter__()
    train_step(segments)
    with quiet_stderr():
        prof.__exit__(None, None, None)
    live = top = 0
    for _, nbytes in sorted((e.time_range.start, e.self_cpu_memory_usage)
                            for e in prof.events()):
        live += nbytes
        top = max(top, live)
    return top


if __name__ == "__main__":
    plans = {"keep everything": (), "every block": every(1, N), "segments of 4": every(4, N),
             "the last block only": ((N, N),)}
    times = interleave({k: (lambda p=p: train_step(p)) for k, p in plans.items()})
    blocks.zero_grad(set_to_none=True)
    base = times["keep everything"].median
    for label, plan in plans.items():
        print(f"{label:20s} peak {peak_bytes(plan) / 2**20:6.2f} MiB, step "
              f"{1e3 * times[label].median:6.2f} ms ({times[label].median / base:.2f}x)")
