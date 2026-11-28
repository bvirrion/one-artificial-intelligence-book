"""The same function lowered by jax.jit to StableHLO, the program XLA receives: MLIR text,
one operation a line, constants broadcast to the tensor's shape. Each line's type
signature is cut after the first, which they all repeat."""
import re
import textwrap

import jax
from xla import X, gelu_sum

text = jax.jit(gelu_sum).lower(X).as_text()
ops = re.findall(r" = stablehlo\.(\w+)", text)
arithmetic = [op for op in ops if op not in ("constant", "broadcast_in_dim")]
print(f"{len(ops)} StableHLO operations, {len(arithmetic)} of them arithmetic:")
print(textwrap.fill(", ".join(arithmetic), 84,
                    initial_indent="  ", subsequent_indent="  "))
body = text[text.index("func.func"):].splitlines()
print(re.sub(r" \{jax.result_info[^}]*\}\)", ")", body[0]))
for line in body[1:-2]:
    line = re.sub(r" : \(?tensor.*$", "", line)                  # the type signature
    print(line.replace(" applies stablehlo.add across dimensions = [0, 1]", " (add, dims 0, 1)"))
