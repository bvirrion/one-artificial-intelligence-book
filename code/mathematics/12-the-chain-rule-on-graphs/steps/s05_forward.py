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


INPUTS = {"w": 3.0, "b": 1.0, "x": 2.0, "y": 1.0}
val = evaluate(GRAPH, INPUTS)
print("seed w:", forward(GRAPH, val, "w"))
print("seed b:", forward(GRAPH, val, "b"))
