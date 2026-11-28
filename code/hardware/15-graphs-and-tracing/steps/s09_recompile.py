"""BASE's first block compiled by torch.compile and called on 12 sequence lengths, 16 to 104:
the first call at each length timed alone, then its steady time, the graphs dynamo built,
and why it rebuilt one. Fresh compile cache; timed on this laptop, one thread."""
import os
import shutil
import tempfile

CACHE = tempfile.mkdtemp(prefix="inductor-")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = CACHE

import torch  # noqa: E402
from graphs import WARNINGS, block, keep_logs  # noqa: E402
from lab.timing import measure  # noqa: E402
from torch._dynamo.utils import counters  # noqa: E402

torch._logging.set_logs(recompiles=True)          # each recompilation's reason, into WARNINGS
keep_logs()
model = block()
compiled = torch.compile(model)
with torch.no_grad():
    for T in range(16, 112, 8):
        x = torch.randn(8, T, 128)
        t = measure(lambda x=x: compiled(x), repeat=20, warmup=3)
        e = measure(lambda x=x: model(x), repeat=20, warmup=3)
        graphs = counters["stats"]["unique_graphs"]
        print(f"T {T:3d}: first call {t.first * 1e3:8.1f} ms, then {t.median * 1e3:5.2f} ms"
              f" (eager {e.median * 1e3:5.2f}); graphs so far {graphs}")
for message in WARNINGS:
    print("recompiled:", message.splitlines()[-1].strip())
shutil.rmtree(CACHE)
