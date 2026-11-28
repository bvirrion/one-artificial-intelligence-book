"""The fusion pass: a node is computed inside the loop of its only user, rather than stored,
when that user is elementwise of the same shape or a sum. Every other node is a group's
root and is stored; inputs are stored already and constants become literals."""

import textwrap

ELEMENTWISE = {"add", "mul", "exp", "gelu"}


def fusible(node, users, output):
    if node.op in ("input", "const") or node is output or len(users[node]) != 1:
        return False
    (user,) = users[node]
    if user.op == "matmul":                        # a product reads each operand many times
        return False
    return user.op == "sum" or (user.op in ELEMENTWISE and user.shape == node.shape)


def fuse(graph):
    """Returns the groups in graph order, each a list of nodes whose last is the root."""
    users = graph.users()
    fused = {n for n in graph.nodes if fusible(n, users, graph.output)}
    groups, owner = {}, {}
    for n in reversed(graph.nodes):                # users before the nodes they read
        if n.op in ("input", "const"):
            continue
        root = owner[users[n][0]] if n in fused else n
        owner[n] = root
        groups.setdefault(root, []).insert(0, n)
    return [groups[r] for r in graph.nodes if r in groups]


def show(groups):
    return "\n".join(textwrap.fill(f"group {g[-1].name}: " + " -> ".join(
        f"{n.op} {n.name}" for n in g), 84, subsequent_indent="    ") for g in groups)
