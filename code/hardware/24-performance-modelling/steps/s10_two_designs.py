"""Two invented accelerators with the same model: A has more arithmetic, B more memory
bandwidth. Which runs a training step of a 7-billion-parameter shape faster, and which a
decode step, at batch 1 and batch 64 with 2,048 tokens of context."""
from lab.accounting import parameters
from lab.gpt import GPTConfig
from lab.perfmodel import Hardware, Op, gpt_ops

A = Hardware("A, more FLOP/s", 400e12, 2e12, op_overhead=5e-6, utilisation=0.5)
B = Hardware("B, more bandwidth", 250e12, 4e12, op_overhead=5e-6, utilisation=0.5)
cfg = GPTConfig(32000, 4096, 32, 32, 2048)
P = parameters(cfg)["total"]


def decode(batch, context=2048, w=2):  # one new token for each sequence, bf16, KV cache
    weights = Op("weights", 2 * P * batch, w * P)
    cache = Op("KV cache", 4 * cfg.layers * context * cfg.d * batch,
               2 * w * cfg.layers * context * cfg.d * batch)
    return [weights, cache]


work = {"training, 8 x 2048 tokens": gpt_ops(cfg, B=8, T=2048, dtype_bytes=2),
        "decode, batch 1": decode(1), "decode, batch 64": decode(64)}
print(f"{P / 1e9:.2f} billion parameters")
for name, ops in work.items():
    a, b = A.compute_time(ops), B.compute_time(ops)
    print(f"{name:26} A {a * 1e3:8.2f} ms  B {b * 1e3:8.2f} ms  "
          f"{'A' if a < b else 'B'} by {max(a, b) / min(a, b):.2f}x")
