"""One training step of n MLP blocks, a_i = W2 gelu(W1 a_(i-1)), as a graph and an order:
forward, then backward from the last block, recomputing the blocks of each checkpointed
segment just before its backward. Parameters are left out: they live the whole step."""
from liveness import Node

B, D, FF = 64, 256, 1024
S, H = B * D * 4, B * FF * 4              # bytes of a block's output and of its hidden u
UP = DOWN = 2 * B * D * FF                # FLOPs of each of the block's two products


def training_step(n, segments=()):
    """segments: (first, last) blocks run under one checkpoint: only the segment's input
    and output are kept; everything inside is recomputed for the backward."""
    inside = {j for s, e in segments for j in range(s, e + 1)}
    end = {e: s for s, e in segments}
    graph, order = {"a0": Node(S)}, ["a0"]

    def add(name, nbytes, inputs, flops):
        graph[name] = Node(nbytes, inputs, flops)
        order.append(name)

    for i in range(1, n + 1):
        add(f"u{i}", H, (f"a{i - 1}",), UP)
        add(f"a{i}", S, (f"u{i}",), DOWN)
    add(f"da{n}", S, (f"a{n}",), 0)                   # the loss's gradient
    for i in range(n, 0, -1):
        if i in end:                                  # recompute the segment, forward
            for j in range(end[i], i + 1):
                a_in = f"a{j - 1}" if j == end[i] else f"a{j - 1}'"
                add(f"u{j}'", H, (a_in,), UP)
                if j < i:
                    add(f"a{j}'", S, (f"u{j}'",), DOWN)
        u = f"u{i}'" if i in inside else f"u{i}"
        a_in = f"a{i - 1}'" if i - 1 in inside and i - 1 not in end else f"a{i - 1}"
        add(f"du{i}", H, (f"da{i}", u), 2 * DOWN)     # through W2 and gelu
        add(f"da{i - 1}", S, (f"du{i}", a_in), 2 * UP)   # through W1, and W1's gradient
    return graph, tuple(order)


def extra_flops(graph):
    """FLOPs of the recomputed operations, the ones whose names end in a prime."""
    return sum(node.flops for name, node in graph.items() if name.endswith("'"))


def every(k, n):
    """Checkpoint segments of k blocks each."""
    return tuple((s, min(s + k - 1, n)) for s in range(1, n + 1, k))
