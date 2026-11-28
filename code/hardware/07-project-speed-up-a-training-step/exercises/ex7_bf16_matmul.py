"""Why bfloat16 autocast is slower on this CPU: one 512 x 512 product in float32 and in
bfloat16, and the two casts autocast adds around each product."""
import common  # noqa: F401
import torch
from lab.timing import measure

torch.set_num_threads(1)
a, b = torch.randn(512, 512), torch.randn(512, 512)
ah, bh = a.bfloat16(), b.bfloat16()
for name, fn in (("float32 product", lambda: a @ b), ("bfloat16 product", lambda: ah @ bh),
                 ("cast to bfloat16", lambda: a.bfloat16()), ("cast back", lambda: ah.float())):
    t = measure(fn, repeat=20, warmup=3).median
    print(f"{name:17s} {t * 1e3:7.3f} ms")
