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


INPUTS = {"w": 3.0, "b": 1.0, "x": 2.0, "y": 1.0}
val = evaluate(GRAPH, INPUTS)
print(val)
