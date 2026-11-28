"""Checkpointing only the last block: its hidden tensor is dropped in the forward and
recomputed at once, since the backward starts there."""
from chain import UP, every, extra_flops, training_step
from liveness import live_bytes, peak

N = 16
for label, segments in (("keep everything", ()), ("checkpoint block 16", ((16, 16),)),
                        ("checkpoint block 1", ((1, 1),)), ("every block", every(1, N))):
    graph, order = training_step(N, segments)
    live = live_bytes(graph, order)
    at = order[live.index(max(live))]
    print(f"{label:20s} peak {peak(graph, order) / 2**20:5.2f} MiB at {at:5s} "
          f"products recomputed: {extra_flops(graph) // UP}")
