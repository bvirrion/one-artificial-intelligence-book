"""Folded stacks to flame-graph rectangles: each frame is a box at its depth, as wide as its
samples, its children laid side by side above it in alphabetical order (a flame graph's x axis
is not time)."""


def rectangles(folded):
    """{'a;b;c': n} -> [(depth, start, width, name)], depth 0 the root."""
    tree = {}
    for line, n in folded.items():
        node = tree
        for name in line.split(";"):
            node = node.setdefault(name, {"#": 0, "kids": {}})
            node["#"] += n
            node = node["kids"]
    boxes = []

    def place(nodes, depth, start):
        for name in sorted(nodes):
            node = nodes[name]
            boxes.append((depth, start, node["#"], name))
            place(node["kids"], depth + 1, start)
            start += node["#"]

    place(tree, 0, 0)
    return boxes
