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


def backward(graph, val, output):
    bar = {name: 0.0 for name in val}
    bar[output] = 1.0
    for name, op, a, b in reversed(graph):
        da, db = local(op, val[a], val[b])
        bar[a] = da * bar[name]
        bar[b] = db * bar[name]
    return bar


TWO_POINTS = [
    ("u1", "mul", "w", "x1"),
    ("v1", "add", "u1", "b"),
    ("e1", "sub", "v1", "y1"),
    ("s1", "mul", "e1", "e1"),
    ("u2", "mul", "w", "x2"),
    ("v2", "add", "u2", "b"),
    ("e2", "sub", "v2", "y2"),
    ("s2", "mul", "e2", "e2"),
    ("L", "add", "s1", "s2"),
]


def broken_slopes(val):
    bar = backward(TWO_POINTS, val, "L")
    return bar["w"], bar["b"]


def true_slopes(val):
    return forward(TWO_POINTS, val, "w")["L"], forward(TWO_POINTS, val, "b")["L"]


def fit(slopes):
    w, b = 0.0, 0.0
    for step in range(101):
        inputs = {"w": w, "b": b, "x1": 1.0, "y1": 2.0, "x2": 3.0, "y2": 3.0}
        val = evaluate(TWO_POINTS, inputs)
        if step in (0, 10, 100):
            print(f"  step {step:3d}: w = {w:.3f}, b = {b:.3f}, L = {val['L']:.3f}")
        dw, db = slopes(val)
        w, b = w - 0.05 * dw, b - 0.05 * db


print("true gradient:")
fit(true_slopes)
print("broken gradient:")
fit(broken_slopes)
