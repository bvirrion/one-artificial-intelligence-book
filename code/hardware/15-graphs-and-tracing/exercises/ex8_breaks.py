"""s08's ten operations at 1,000 floats, written out line by line with 0, 1, 2, 4 and 9 graph
breaks between them (no break inside a loop): graphs counted, then the steady time per call.
Fresh compile cache; timed on this laptop, one thread, interleaved."""
import os
import shutil
import tempfile

CACHE = tempfile.mkdtemp(prefix="inductor-")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = CACHE

import common  # noqa: E402,F401
import torch  # noqa: E402
import torch._dynamo as dynamo  # noqa: E402
from graphs import WARNINGS  # noqa: E402,F401
from lab.timing import interleave  # noqa: E402


def chain_with(breaks):
    """Ten operations as straight-line code, a break after every 10 / (breaks + 1) of them."""
    lines, every = ["def chain(x):"], 10 / (breaks + 1)
    for i in range(10):
        if breaks and i and int(i / every) != int((i - 1) / every):
            lines.append("    dynamo.graph_break()")
        lines.append("    x = x * 1.01" if i % 2 == 0 else "    x = x + 0.5")
    lines.append("    return x")
    space = {"dynamo": dynamo}
    exec("\n".join(lines), space)
    return space["chain"]


x = torch.randn(1_000)
fns = {}
for b in (0, 1, 2, 4, 9):
    dynamo.reset()
    assert dynamo.explain(chain_with(b))(x).graph_count == b + 1
    fns[b] = torch.compile(chain_with(b))
dynamo.reset()
fns = {b: torch.compile(chain_with(b)) for b in fns}
runs = interleave({b: (lambda f=f: f(x)) for b, f in fns.items()}, rounds=15, repeat=200)
for b in fns:
    print(f"{b} breaks, {b + 1} graphs: {runs[b].median * 1e6:6.1f} us a call")
shutil.rmtree(CACHE)
