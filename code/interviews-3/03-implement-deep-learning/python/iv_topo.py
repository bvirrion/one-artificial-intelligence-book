def topo_order(root):
    """Every node reachable from root, each after all of its parents, with an
    explicit stack: no recursion, so no depth limit."""
    order, seen, stack = [], set(), [(root, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)  # all its parents are already in `order`
            continue
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack.append((node, True))
        stack.extend((p, False) for p in node.parents if id(p) not in seen)
    return order


def backward(root):
    root.grad = 1.0
    for node in reversed(topo_order(root)):  # a node after every node that uses it
        node.push()
