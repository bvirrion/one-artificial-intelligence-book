"""torch.jit.trace runs the function on an example and records the
operations it saw: the branch the example took becomes the whole program, with a
warning, and on inputs of the other sign the trace is wrong."""
import textwrap
import warnings

import torch
from s04_fx_if import branch

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    traced = torch.jit.trace(branch, torch.ones(3))
for kind, message in sorted({(w.category.__name__, str(w.message).split(". ")[0])
                             for w in caught}):
    print(textwrap.fill(f"{kind}: {message}.", 84, subsequent_indent="  "))
print(traced.code.strip())
x = -torch.arange(1.0, 4.0)
print("python:", branch(x), " trace:", traced(x))
