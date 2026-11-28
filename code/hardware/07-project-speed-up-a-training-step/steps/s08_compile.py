"""torch.compile on SMALL, with a fresh compile cache: the first step (which compiles), the
steady step against eager, what compiling cost, and whether the answer is the same."""
import os
import shutil
import tempfile
import time

CACHE = tempfile.mkdtemp(prefix="inductor-")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = CACHE  # no kernel compiled by an earlier run is reused

import torch  # noqa: E402
from acceptance import answer, verdict  # noqa: E402
from lab.timing import interleave, ratio_interval  # noqa: E402
from project import Setup  # noqa: E402


def compiled():
    setup = Setup()
    setup.model = torch.compile(setup.model)  # same parameters: the optimiser still holds them
    return setup


eager, fast = Setup(), compiled()
start = time.perf_counter()
eager.step()
first_eager = time.perf_counter() - start
start = time.perf_counter()
fast.step()  # traces the model, generates C++ for its kernels and compiles them
first_compiled = time.perf_counter() - start
runs = interleave({"eager": eager.step, "compiled": fast.step}, rounds=25, repeat=10, warmup=5)
ratio, low, high = ratio_interval(runs["eager"], runs["compiled"])
e, c = runs["eager"].median, runs["compiled"].median
print(f"first step: eager {first_eager * 1e3:.0f} ms, compiled {first_compiled:.1f} s")
print(f"steady step: eager {e * 1e3:.1f} ms, compiled {c * 1e3:.1f} ms")
print(f"compiled / eager {ratio:.3f} [{low:.3f}, {high:.3f}]: {verdict(low, high)}")
cost = first_compiled - c
print(f"compile cost: {cost:.1f} s, the time of {cost / e:,.0f} eager steps")
diff, same = answer(compiled, margin=1e-3)
print(f"losses, 200 steps: max |difference| {diff:.1e}: {same}")
shutil.rmtree(CACHE)
