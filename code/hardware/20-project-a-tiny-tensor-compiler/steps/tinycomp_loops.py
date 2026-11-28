"""Lowering one group to a loop IR: a loop nest over the root's shape, and in it the scalar
code of every node of the group. Statements are tuples: ("for", var, extent, body),
("load", v, buffer, index), ("op", v, operator, args), ("init", v), ("acc", v, x) and
("store", buffer, index, v). Indices are affine expressions, kept as text."""


def index(shape, ctx, idx):
    """The offset of an operand of `shape` read at `idx`, an index into the shape `ctx` it
    broadcasts to: row-major strides, and no term for a broadcast axis."""
    shape = (1,) * (len(ctx) - len(shape)) + shape
    terms, stride = [], 1
    for size, var in reversed(list(zip(shape, idx, strict=True))):
        if size != 1:
            terms.insert(0, var if stride == 1 else f"{var}*{stride}")
        stride *= size
    return " + ".join(terms) or "0"


class Lowering:
    def __init__(self, members, indexer=index):
        self.members, self.indexer = set(members), indexer
        self.reads, self.values, self.loops = [], 0, 0

    def fresh(self):
        self.values += 1
        return f"v{self.values}"

    def value(self, n, ctx, idx, body):
        """Appends to body the code computing n at idx; returns the scalar holding it."""
        if n.op == "const":
            return repr(n.value)
        if n not in self.members:                   # stored by another group, or an input
            if n not in self.reads:
                self.reads.append(n)
            v = self.fresh()
            body.append(("load", v, n.name, self.indexer(n.shape, ctx, idx)))
            return v
        if n.op in ("sum", "matmul"):
            k, inner = f"k{self.loops}", []
            self.loops += 1
            acc = self.fresh()
            body.append(("init", acc))
            if n.op == "sum":
                (a,) = n.inputs
                x = self.value(a, a.shape, (*idx, k), inner)
            else:
                a, b = n.inputs
                p = self.value(a, a.shape, (idx[0], k), inner)
                q = self.value(b, b.shape, (k, idx[1]), inner)
                x = self.fresh()
                inner.append(("op", x, "mul", (p, q)))
            inner.append(("acc", acc, x))
            body.append(("for", k, n.inputs[0].shape[-1], inner))
            return acc
        args = tuple(self.value(i, n.shape, idx, body) for i in n.inputs)
        v = self.fresh()
        body.append(("op", v, n.op, args))
        return v


def lower(group, indexer=index):
    """A kernel: (name, buffers read, output buffer, loop nest)."""
    root = group[-1]
    low = Lowering(group, indexer)
    idx = tuple(f"i{d}" for d in range(len(root.shape)))
    body = []
    v = low.value(root, root.shape, idx, body)
    body.append(("store", root.name, index(root.shape, root.shape, idx), v))
    for d in reversed(range(len(root.shape))):
        body = [("for", idx[d], root.shape[d], body)]
    return root.name, [r.name for r in low.reads], root.name, body


def show(kernel):
    name, reads, out, body = kernel
    lines = [f"kernel {name}({', '.join(reads)}) -> {out}"]

    def emit(stmts, d):
        pad = "  " * d
        for s in stmts:
            if s[0] == "for":
                lines.append(f"{pad}for {s[1]} in 0..{s[2]}:")
                emit(s[3], d + 1)
            elif s[0] == "load":
                lines.append(f"{pad}{s[1]} = load {s[2]}[{s[3]}]")
            elif s[0] == "op":
                lines.append(f"{pad}{s[1]} = {s[2]} {', '.join(s[3])}")
            elif s[0] == "init":
                lines.append(f"{pad}{s[1]} = 0")
            elif s[0] == "acc":
                lines.append(f"{pad}{s[1]} += {s[2]}")
            else:
                lines.append(f"{pad}store {s[1]}[{s[2]}] = {s[3]}")
    emit(body, 1)
    return "\n".join(lines)
