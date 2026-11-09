"""Every rank wants every rank's step time: an all-gather of one number per step, against the gradient's all-reduce."""
import time

import torch
from lab.collectives import all_gather
from ranks import run

EVERY = {"never": 0, "every step": 1, "every 50 steps": 50}


def run_with(every):
    def hook(rank, step, info, group):
        if every and step % every == 0:
            began = time.perf_counter()
            all_gather(group, torch.tensor([sum(v for k, v in info.items() if k != "loss")]))
            COST.append(time.perf_counter() - began)

    def finish(rank, group, tracer):
        reduce = sorted(e["dur"] for e in tracer.events if e["name"] == "all-reduce")
        return sorted(COST)[len(COST) // 2] if COST else 0.0, reduce[len(reduce) // 2] / 1e6

    COST.clear()
    return run(29940, steps=200, hook=hook, finish=finish)[0]


COST = []
for name, every in EVERY.items():
    began = time.perf_counter()
    gather, reduce = run_with(every)
    print(f"{name:15} gather {gather * 1e6:6.0f} us  all-reduce of the gradient {reduce * 1e6:6.0f} us  "
          f"run {time.perf_counter() - began:5.2f} s")
print("bytes: the gradient 37,376 floats, 149,504 bytes; the step times 4 floats, 16 bytes")


def only_rank_0(rank, step, info, group):
    if rank == 0 and step == 10:  # the gather is called by one rank, the others go on to the next all-reduce
        all_gather(group, torch.tensor([info["forward"]]))


for rank, result in sorted(run(29940, steps=20, hook=only_rank_0, timeout=5).items()):
    print(f"rank {rank}: {result}")
