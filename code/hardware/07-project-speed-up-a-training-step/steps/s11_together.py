"""The changes that made the step faster, combined: SDPA attention with fused AdamW, then also
compiled. Each combination's measured ratio against the product of the single ratios."""
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

CACHE = tempfile.mkdtemp(prefix="inductor-")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = CACHE

import torch  # noqa: E402
from acceptance import answer, speed  # noqa: E402
from project import Setup  # noqa: E402
from s06_attention import FusedAttention, with_attention  # noqa: E402

OUT = Path(__file__).parents[1] / "outputs"


def single(stem, name):
    """The ratio a step printed for one change, read from its captured output."""
    text = (OUT / f"{stem}.txt").read_text()
    found = re.search(re.escape(name) + r":\n\s+time / baseline ([\d.]+)", text)
    return float(found.group(1))


def fused_sdpa():
    setup = with_attention(FusedAttention)
    return Setup(model=setup.model, adamw={"fused": True})


def all_three():
    setup = fused_sdpa()
    setup.model = torch.compile(setup.model)
    return setup


sdpa = single("s06_attention", "SDPA attention")
fused = single("s05_fused_adamw", "AdamW fused")
text = (OUT / "s08_compile.txt").read_text()
compiled = float(re.search(r"compiled / eager ([\d.]+)", text).group(1))
COMBINED = (("SDPA + fused AdamW", fused_sdpa, sdpa * fused),
            ("SDPA + fused AdamW + compile", all_three, sdpa * fused * compiled))
for name, make, product in COMBINED:
    setup = make()
    start = time.perf_counter()
    setup.step()  # a compiled model compiles here, outside the timing
    first = time.perf_counter() - start
    ratio, low, high = speed(setup)
    diff, same = answer(make, margin=1e-3)
    print(f"{name}: measured {ratio:.3f} [{low:.3f}, {high:.3f}], "
          f"product of singles {product:.3f}")
    print(f"  losses, 200 steps: max |difference| {diff:.1e}: {same}")
    print(f"  first step {first:.2f} s")
shutil.rmtree(CACHE)
