import resource

from lab.base_model import BASE
from lab.kv import KVCache


def kv_bytes(cfg, B, T, kv_heads=None, dtype_bytes=4):
    """Keys and values for B sequences of T tokens: 2 tensors x layers x kv_heads x d_h per token."""
    kv_heads = kv_heads or cfg.heads
    return 2 * cfg.layers * B * T * kv_heads * cfg.head_d * dtype_bytes


print(f"per token per sequence: {kv_bytes(BASE, 1, 1):,} bytes; one full block: {kv_bytes(BASE, 1, 128):,}")
print(f"if K and V were shared by groups of 2 heads: {kv_bytes(BASE, 1, 1, kv_heads=2):,}; by all 4: "
      f"{kv_bytes(BASE, 1, 1, kv_heads=1):,}")
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
caches = [KVCache(BASE, batch_size=64)]
for c in caches:
    c.keys.fill_(1.0)  # touch the pages, so that the system really gives them
    c.values.fill_(1.0)
after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(f"64 sequences at T=128: formula {kv_bytes(BASE, 64, 128) / 2**20:.1f} MiB, "
      f"peak resident memory grew by {(after - before) / 1024:.1f} MiB")
print(f"a large model, 80 layers, 8 kv heads of 128, float16, 32,768 tokens: "
      f"{2 * 80 * 32_768 * 8 * 128 * 2 / 2**30:.1f} GiB per sequence")
