"""An unsigned array multiplier built from gates, as a list: AND gates make the partial
products, and each row is added to the running sum by a ripple of half and full adders.
Each gate has two inputs; a full adder is five gates, a half adder two.

    python steps/arraymult.py 8 > mult.v     # the 8-bit multiplier as gate-level Verilog
"""
import sys


class Netlist:
    def __init__(self, n):
        self.n, self.gates = n, []  # (kind, output, input, input)

    def gate(self, kind, x, y):
        out = f"w{len(self.gates)}"
        self.gates.append((kind, out, x, y))
        return out

    def half(self, x, y):
        return self.gate("xor", x, y), self.gate("and", x, y)

    def full(self, x, y, c):
        s = self.gate("xor", x, y)
        carry = self.gate("or", self.gate("and", x, y), self.gate("and", s, c))
        return self.gate("xor", s, c), carry


def multiplier(n):
    """The netlist of an n x n multiplier, its 2n product bits, and where each row begins."""
    net = Netlist(n)
    rows = [[net.gate("and", f"a[{j}]", f"b[{i}]") for j in range(n)]  # partial products
            for i in range(n)]
    product, running, starts = [rows[0][0]], rows[0][1:], []
    for row in rows[1:]:  # row i has weights i .. i+n-1; the running sum holds i .. i+n-2
        starts.append(len(net.gates))
        new, carry = [], None
        for j, x in enumerate(row):
            y = running[j] if j < len(running) else None
            if y is None and carry is None:
                s, carry = x, None
            elif y is None or carry is None:
                s, carry = net.half(x, y if carry is None else carry)
            else:
                s, carry = net.full(x, y, carry)
            new.append(s)
        product.append(new[0])
        running = new[1:] + [carry]
    return net, product + running, starts


def evaluate(net, product, a, b, mask):
    """Run the netlist on many input pairs at once: bit k of every wire's integer is pair k.
    a[j] and b[i] are the integers of the input bits; mask has one bit set per pair."""
    ops = {"and": int.__and__, "or": int.__or__, "xor": int.__xor__}
    value = {f"a[{j}]": a[j] for j in range(net.n)} | {f"b[{i}]": b[i] for i in range(net.n)}
    for kind, out, x, y in net.gates:
        value[out] = ops[kind](value[x], value[y]) & mask
    return [value[w] for w in product]


def verilog(n):
    """The netlist as a gate-level Verilog module mult(a, b, p) of Verilog's own primitives."""
    net, product, _ = multiplier(n)
    lines = [f"module mult(input wire [{n - 1}:0] a, input wire [{n - 1}:0] b,",
             f"            output wire [{2 * n - 1}:0] p);"]
    lines += [f"    wire {out};" for _, out, _, _ in net.gates]
    lines += [f"    {kind} g{k} ({out}, {x}, {y});"
              for k, (kind, out, x, y) in enumerate(net.gates)]
    lines += [f"    assign p[{k}] = {w};" for k, w in enumerate(product)]
    return "\n".join(lines + ["endmodule"]) + "\n"


if __name__ == "__main__":
    print(verilog(int(sys.argv[1])), end="")
