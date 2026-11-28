"""The naive interpreter: each node evaluated in turn by NumPy, each result a new array kept
to the end. It counts the bytes it allocates and the bytes each operation reads and writes."""
import numpy as np

C = 0.7978845608                                   # sqrt(2 / pi), for GELU's tanh form


def gelu(a):
    out = a * a                                    # one new array; the rest works in place
    out *= a
    out *= 0.044715
    out += a
    out *= C
    np.tanh(out, out=out)
    out += 1
    out *= a
    out *= 0.5
    return out


KERNELS = {"add": np.add, "mul": np.multiply, "exp": np.exp, "gelu": gelu,
           "sum": lambda a: a.sum(axis=-1), "matmul": np.matmul}


def interpret(graph, inputs):
    """Returns the output and {"allocated": bytes, "moved": bytes read and written}."""
    values, stats = {}, {"allocated": 0, "moved": 0}
    for n in graph.nodes:
        if n.op == "input":
            values[n] = np.ascontiguousarray(inputs[n.name], dtype=np.float64)
            assert values[n].shape == n.shape, (n.name, values[n].shape, n.shape)
        elif n.op == "const":
            values[n] = np.float64(n.value)
        else:
            args = [values[i] for i in n.inputs]
            values[n] = np.asarray(KERNELS[n.op](*args))
            stats["allocated"] += values[n].nbytes
            stats["moved"] += sum(a.nbytes for a in args) + values[n].nbytes
    return values[graph.output], stats
