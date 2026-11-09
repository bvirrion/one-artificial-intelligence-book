GRAPH = [
    ("u", "mul", "w", "x"),
    ("v", "add", "u", "b"),
    ("e", "sub", "v", "y"),
    ("L", "mul", "e", "e"),
]
OPS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
}


def evaluate(graph, inputs):
    val = dict(inputs)
    for name, op, a, b in graph:
        val[name] = OPS[op](val[a], val[b])
    return val


def local(op, a, b):
    """How the node's value moves per unit of each input: (with a, with b)."""
    if op == "add":
        return 1.0, 1.0
    if op == "sub":
        return 1.0, -1.0
    return b, a


def forward(graph, val, seed):
    dot = {name: 0.0 for name in val}
    dot[seed] = 1.0
    for name, op, a, b in graph:
        da, db = local(op, val[a], val[b])
        dot[name] = da * dot[a] + db * dot[b]
    return dot


def depth_first(graph, output):
    nodes = {n[0]: n for n in graph}
    order, seen = [], set()

    def visit(name):
        if name in nodes and name not in seen:
            seen.add(name)
            order.append(nodes[name])
            visit(nodes[name][2])
            visit(nodes[name][3])

    visit(output)
    return order


def backward(graph, val, output):
    bar = {name: 0.0 for name in val}
    bar[output] = 1.0
    for name, op, a, b in depth_first(graph, output):
        da, db = local(op, val[a], val[b])
        bar[a] += da * bar[name]
        bar[b] += db * bar[name]
    return bar


DIAMOND = [
    ("p", "mul", "w", "x"),
    ("q", "add", "p", "one"),
    ("r", "sub", "three", "p"),
    ("L", "mul", "q", "r"),
]
INPUTS = {"w": 1.0, "x": 2.0, "one": 1.0, "three": 3.0}
val = evaluate(DIAMOND, INPUTS)
print("values:", val)
print("backward:", backward(DIAMOND, val, "L")["w"])
print("forward: ", forward(DIAMOND, val, "w")["L"])


def loss(w):
    return evaluate(DIAMOND, {**INPUTS, "w": w})["L"]


h = 1e-6
print("check:   ", (loss(1.0 + h) - loss(1.0 - h)) / (2 * h))
