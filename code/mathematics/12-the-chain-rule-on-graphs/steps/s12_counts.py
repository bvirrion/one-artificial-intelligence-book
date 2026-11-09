COUNT = {"visits": 0}
OPS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
}


def evaluate(graph, inputs):
    val = dict(inputs)
    for name, op, a, b in graph:
        COUNT["visits"] += 1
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
        COUNT["visits"] += 1
        da, db = local(op, val[a], val[b])
        dot[name] = da * dot[a] + db * dot[b]
    return dot


def backward(graph, val, output):
    bar = {name: 0.0 for name in val}
    bar[output] = 1.0
    for name, op, a, b in reversed(graph):
        COUNT["visits"] += 1
        da, db = local(op, val[a], val[b])
        bar[a] += da * bar[name]
        bar[b] += db * bar[name]
    return bar


def line_graph(n):
    """L = (w0 x0 + w1 x1 + ... - y)^2, with n weights to differentiate."""
    graph = [("t0", "mul", "w0", "x0")]
    for i in range(1, n):
        graph.append((f"m{i}", "mul", f"w{i}", f"x{i}"))
        graph.append((f"t{i}", "add", f"t{i - 1}", f"m{i}"))
    graph.append(("e", "sub", f"t{n - 1}", "y"))
    graph.append(("L", "mul", "e", "e"))
    return graph


def inputs_for(n):
    weights = {f"w{i}": 0.5 for i in range(n)}
    return {**weights, **{f"x{i}": 1.0 + i / n for i in range(n)}, "y": 1.0}


def counted(n):
    """Node visits to get all n slopes, by each of the three methods."""
    graph, inputs = line_graph(n), inputs_for(n)
    COUNT["visits"] = 0
    h = 1e-6
    for i in range(n):
        evaluate(graph, {**inputs, f"w{i}": inputs[f"w{i}"] + h})
        evaluate(graph, {**inputs, f"w{i}": inputs[f"w{i}"] - h})
    differences = COUNT["visits"]
    COUNT["visits"] = 0
    val = evaluate(graph, inputs)
    slopes = [forward(graph, val, f"w{i}")["L"] for i in range(n)]
    sweeps = COUNT["visits"]
    COUNT["visits"] = 0
    val = evaluate(graph, inputs)
    bar = backward(graph, val, "L")
    reverse = COUNT["visits"]
    assert all(abs(bar[f"w{i}"] - slopes[i]) < 1e-9 for i in range(n))
    return differences, sweeps, reverse


if __name__ == "__main__":
    print("     n   finite differences     forward    backward")
    for n in (1, 10, 100, 1000):
        print("{:6d} {:20d} {:11d} {:11d}".format(n, *counted(n)))
