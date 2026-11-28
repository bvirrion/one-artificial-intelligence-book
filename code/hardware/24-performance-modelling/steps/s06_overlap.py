"""How much of s05's all-reduce can hide behind compute. First overlap as a free fraction;
then a schedule: gradients are ready layer by layer as the backward pass runs from the head
down, each bucket is all-reduced once it is full and the link is free, and the forward pass
and the optimiser hide nothing."""
from fitted import fitted
from lab.accounting import parameters
from lab.base_model import BASE
from lab.perfmodel import gpt_ops, overlapped, ring_all_reduce

P, LINK, ALPHA = 8, 1e9 / 8, 50e-6  # s05's ring: 8 ranks, gigabit links, 50 us a step
hw, ops = fitted(), gpt_ops(BASE, B=8, T=128)
compute = hw.compute_time(ops)
comm = ring_all_reduce(4 * parameters(BASE)["total"], P, ALPHA, LINK)
for f in (0, 0.25, 0.5, 0.75, 1):
    print(f"overlap {f:4.2f}: step {overlapped(compute, comm, f) * 1e3:6.1f} ms")

back = [op for op in ops if op.name.endswith(", backward")]
in_layers = sum(hw.op_time(op) for op in back if op.count == BASE.layers) / BASE.layers
p = parameters(BASE)
at_top = sum(hw.op_time(op) for op in back if op.count == 1 and "emb" not in op.name)
grads = [("head and final norm", 4 * (p["head"] + 2 * BASE.d), at_top)]  # (name, bytes, s)
blocks = p["attention"] + p["feed_forward"] + p["norms"] - 2 * BASE.d  # less the final norm
grads += [(f"block {b}", 4 * blocks // BASE.layers, in_layers)
          for b in range(BASE.layers, 0, -1)]
grads += [("embeddings", 4 * (p["token"] + p["position"]), hw.op_time(back[0]))]
adamw = hw.op_time(ops[-1])


def schedule(bucket_bytes):
    """The step when gradients go out in buckets of at least bucket_bytes, one at a time."""
    clock = link_free = compute - sum(t for _, _, t in grads) - adamw  # the forward pass
    pending = 0
    for i, (_, nbytes, seconds) in enumerate(grads):
        clock += seconds
        pending += nbytes
        if pending >= bucket_bytes or i == len(grads) - 1:
            link_free = max(link_free, clock) + ring_all_reduce(pending, P, ALPHA, LINK)
            pending = 0
    return max(clock, link_free) + adamw


for name, size in (("one bucket at the end", float("inf")), ("buckets of 1 MB", 1e6),
                   ("a bucket per block", 0)):
    step = schedule(size)
    print(f"{name:22} step {step * 1e3:6.1f} ms, overlap {(compute + comm - step) / comm:4.2f}")
