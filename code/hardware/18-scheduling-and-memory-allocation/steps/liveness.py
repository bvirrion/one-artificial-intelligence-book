"""Graphs of tensors and the bytes an order of execution keeps alive: chapter 18's helpers."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Node:
    nbytes: int                       # the tensor this operation writes
    inputs: tuple = ()                # the names of the tensors it reads
    flops: int = 0


def last_uses(graph, order, keep=()):
    """Position in the order of each tensor's last reader; `keep` lives to the end."""
    pos = {name: i for i, name in enumerate(order)}
    last = {name: (len(order) if name in keep else pos[name]) for name in order}
    for name in order:
        for i in graph[name].inputs:
            last[i] = max(last[i], pos[name])
    return last


def live_bytes(graph, order, keep=()):
    """Bytes alive while each operation runs: its inputs, its output, and every tensor
    written before it that a later operation still reads."""
    last = last_uses(graph, order, keep)
    return [sum(graph[m].nbytes for m in order[:i + 1] if last[m] >= i)
            for i in range(len(order))]


def peak(graph, order, keep=()):
    return max(live_bytes(graph, order, keep))


def is_valid(graph, order):
    """Every operation once, after the operations that write its inputs."""
    done = set()
    for name in order:
        if not set(graph[name].inputs) <= done:
            return False
        done.add(name)
    return len(done) == len(graph) == len(order)


def topological_orders(graph, done=()):
    """Every valid order of a small graph."""
    if len(done) == len(graph):
        yield done
    for name, node in graph.items():
        if name not in done and set(node.inputs) <= set(done):
            yield from topological_orders(graph, done + (name,))


def greedy_order(graph, keep=()):
    """Run next the ready operation that adds the fewest bytes: its output, less the
    inputs it is the last to read."""
    order = []
    users = {n: {m for m, node in graph.items() if n in node.inputs} for n in graph}

    def added(name):
        freed = sum(graph[i].nbytes for i in set(graph[name].inputs)
                    if i not in keep and users[i] - set(order) == {name})
        return graph[name].nbytes - freed

    while len(order) < len(graph):
        ready = [n for n, node in graph.items()
                 if n not in order and set(node.inputs) <= set(order)]
        order.append(min(ready, key=added))
    return tuple(order)
