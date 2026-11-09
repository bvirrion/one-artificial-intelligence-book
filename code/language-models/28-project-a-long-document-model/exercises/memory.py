"""One training step of a design under a memory limit of its own: memory.py DESIGN L BATCH LIMIT_MB.

The limit is set on this process's address space, LIMIT_MB above what it holds once the model is built, so that a
step that needs more fails here with an allocation error instead of reaching the machine's limit. Prints one line:
the growth of the resident set over the step in MB, or that the allocation failed."""
import resource
import sys
from pathlib import Path

import torch
from lab.needle import needle_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
from project import build  # noqa: E402


def size(field):
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field):
            return int(line.split()[1]) // 1024  # MB
    raise KeyError(field)


design, L, batch, limit = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
torch.manual_seed(0)
model = build(design, L)
x = torch.randint(528, (batch, L))
docs = type("Docs", (), {"x": x, "y": x, "answers": x[:, -2]})
before = size("VmRSS")
resource.setrlimit(resource.RLIMIT_AS, ((size("VmSize") + limit) << 20,) * 2)
try:
    needle_loss(model(x), docs).backward()
    print(f"{design} L={L} batch={batch}: {size('VmHWM') - before} MB")
except (RuntimeError, MemoryError) as error:
    print(f"{design} L={L} batch={batch}: allocation failed ({type(error).__name__})")
