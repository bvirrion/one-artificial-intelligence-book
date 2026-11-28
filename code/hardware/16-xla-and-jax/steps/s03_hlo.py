"""The function compiled by XLA for this CPU: the optimised HLO, its fusions and their kinds,
and the order the entry computation runs them in, one op a line, wrapped."""
import re
import textwrap

import jax
from xla import X, gelu_sum, hlo

text = hlo(jax.jit(gelu_sum).lower(X).compile())
fusions = re.findall(r"= \S+ fusion\(.*?kind=(\w+), calls=%(\S+)", text)
print("fusions:", [f"{name} ({kind})" for kind, name in fusions])
entry = text[text.index("ENTRY"):].split("\n}")[0]
for line in entry.splitlines():
    print(textwrap.fill(line, 88, subsequent_indent="      "))
fused = text[text.index("%fused_computation "):].split("\n}")[0]
ops = re.findall(r"= \S+ ([\w-]+)\(", fused)
print(f"inside the fusion: {len(ops)} ops,",
      ", ".join(sorted({op for op in ops if op != "parameter"})))
