"""s09's block at sequence lengths 128 to 4096, budget half its bytes: what is recomputed,
and what it costs against recomputing the whole block."""
import common  # noqa: F401
from block import selective, tensors
from lab.gpt import GPTConfig

cfg = GPTConfig(vocab_size=528, d=512, heads=8, layers=1, block_size=4096)
for T in (128, 512, 1024, 4096):
    table = tensors(cfg, B=8, T=T)
    total, forward = (sum(v[i] for v in table.values()) for i in (0, 1))
    dropped, kept, flops = selective(table, total / 2)
    attention = sum(table[n][0] for n in ("scores", "softmax")) / total
    print(f"T {T:4d}: scores and softmax {100 * attention:4.1f} % of the bytes; recompute "
          f"{100 * flops / forward:5.1f} % of a forward ({len(dropped)} tensors)")
