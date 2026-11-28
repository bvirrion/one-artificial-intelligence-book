"""A first code generator that named each C buffer after its node, on a graph whose
input is called exp: the parameter hides the C function exp; g++ refuses the file."""
import textwrap

from tinycomp_c import CompileError, compile_graph
from tinycomp_graph import Graph

g = Graph()
g.exp(g.input("exp", (4, 8)) * 2.0)
try:
    compile_graph(g, cname=lambda name: name)      # the buffer is called exp
except CompileError as error:
    for line in str(error).splitlines():
        if "error:" in line:
            print(textwrap.fill(line, 84))
    raise SystemExit(1) from None
