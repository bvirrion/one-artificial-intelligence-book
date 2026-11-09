from lab.base_model import BASE
from lab.gpt import GPTConfig

LLAMA = GPTConfig(32000, 4096, 32, 32, 2048)  # LLaMA 6.7B (ch. 9)
OPT_66B = GPTConfig(50272, 9216, 72, 64, 2048)  # OPT's table 1: 64 layers, width 9216
LINKS = {"25 Gb/s": 25e9 / 8, "200 Gb/s": 200e9 / 8, "600 GB/s": 600e9}  # bytes per second


def kv_bytes(cfg, tokens, width):
    """What the split moves: every layer's keys and values at every position, and 8 bytes."""
    return 8 + 2 * cfg.layers * cfg.d * tokens * width


CASES = [("BASE, 4 bytes", BASE, 4, 8), ("BASE, 4 bytes", BASE, 4, 127),
         ("6.7B, 2 bytes", LLAMA, 2, 1024), ("6.7B, 2 bytes", LLAMA, 2, 8192),
         ("OPT-66B, 2 bytes", OPT_66B, 2, 512)]
print("model             tokens          bytes  per token   25 Gb/s  200 Gb/s  600 GB/s, ms")
for name, cfg, width, tokens in CASES:
    n = kv_bytes(cfg, tokens, width)
    ms = "".join(f"{1000 * n / rate:10.3f}" for rate in LINKS.values())
    print(f"{name:16} {tokens:7} {n:14,} {(n - 8) // tokens:10,}{ms}")
print(f"OPT-66B at 512 tokens: {kv_bytes(OPT_66B, 512, 2) / 2**30:.3f} GiB")
