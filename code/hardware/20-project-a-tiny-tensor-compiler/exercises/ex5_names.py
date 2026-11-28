"""Input names against the code generator's b_ prefix: which compile, and which still break
the C++? A sanitising rule that makes every name a fresh identifier, checked on the same."""
import re
import textwrap

import common  # noqa: F401
from tinycomp_c import CompileError, compile_graph
from tinycomp_graph import Graph

NAMES = ["exp", "gelu", "v1", "x.0", "1x", "b x"]


def build(name):
    g = Graph()
    g.exp(g.input(name, (2, 3)) * 2.0)
    return g


def first_error(name, cname):
    try:
        compile_graph(build(name), cname=cname)
        return "compiles"
    except CompileError as error:
        return next(line for line in str(error).splitlines() if "error:" in line)


def sanitised(name):
    """Letters, digits and underscores only, a prefix no generated name uses, and a hash
    of the original so that x.0 and x_0 stay apart."""
    return f"in_{re.sub(r'[^0-9A-Za-z_]', '_', name)}_{sum(map(ord, name)) % 997}"


for rule, cname in (("prefix b_", None), ("sanitised", sanitised)):
    print(f"{rule}:")
    for name in NAMES:
        result = first_error(name, cname) if cname else first_error(name, lambda n: f"b_{n}")
        print(textwrap.fill(f"{name!r:7s} {result}", 84, subsequent_indent="          "))
