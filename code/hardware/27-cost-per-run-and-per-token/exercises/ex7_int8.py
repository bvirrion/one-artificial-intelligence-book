"""Exercise 27.7: int8 weights with a bfloat16 KV cache, against bfloat16 throughout, on the
H100 at context 2048: cost per million tokens at batch 1 and 16, and the largest batch."""
import common  # noqa: F401
from inputs import PRICE_HOUR, part
from lab.perfmodel import Op
from serving import P, cfg

h100 = part("H100")


def cost(batch, wbytes, context=2048):
    kv = 2 * 2 * cfg.layers * context * cfg.d
    ops = [Op("weights", 2 * P * batch, wbytes * P),
           Op("KV cache", 4 * cfg.layers * context * cfg.d * batch, kv * batch)]
    fits = max(b for b in range(1, 4097) if wbytes * P + kv * b <= 80e9)
    return PRICE_HOUR["H100"] / 3600 * h100.compute_time(ops) / batch * 1e6, fits


for name, w in (("bf16 weights", 2), ("int8 weights", 1)):
    (c1, fits), (c16, _) = cost(1, w), cost(16, w)
    print(f"{name}: batch 1 ${c1:.3f}, batch 16 ${c16:.3f}; batch up to {fits}")
