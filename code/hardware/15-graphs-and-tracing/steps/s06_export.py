"""torch.export of the block with the sequence length left free. Asked for lengths 2 to 128,
it refuses and names the guard the program needs; left to choose, it exports one graph of
ATen operations, a signature saying what each input is, and the range it derived."""
import textwrap
from collections import Counter

import torch
from graphs import block
from torch.export import Dim, export

model, x = block(), torch.randn(2, 64, 128)
try:
    export(model, (x,), dynamic_shapes={"x": {1: Dim("T", min=2, max=128)}})
except Exception as error:                                   # a UserError, said plainly
    line = next(s.strip() for s in str(error).splitlines() if s.strip().startswith("- Not"))
    print(textwrap.fill(f"{type(error).__name__}: {line}", 88, subsequent_indent="  "))
program = export(model, (x,), dynamic_shapes={"x": {1: Dim.AUTO}})
graph = program.graph_module.graph
ops = Counter(str(n.target) for n in graph.nodes if n.op == "call_function")
print(f"{len(graph.nodes)} nodes, {sum(ops.values())} operations:")
for op, n in ops.most_common():
    print(f"  {op:30s} {n}")
kinds = Counter(spec.kind.name for spec in program.graph_signature.input_specs)
print("inputs:", dict(kinds))
print("lengths:", [str(r) for r in program.range_constraints.values()])
for T in (100, 128):
    y = torch.randn(2, T, 128)
    try:
        print(f"length {T}: equal to eager", torch.equal(program.module()(y), model(y)))
    except AssertionError as error:                       # a guard checked at every call
        print(f"length {T}: AssertionError: {error}")
