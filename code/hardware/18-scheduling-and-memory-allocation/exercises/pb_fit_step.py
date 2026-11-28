"""Weekend problem: fit BASE's training step (B = 32, T = 128, fp32, AdamW) into 85 % of the
bytes it needs. Three plans, by recomputed FLOPs: checkpoint every block, checkpoint the
fewest whole blocks, recompute single tensors by bytes per FLOP across all blocks."""
import common  # noqa: F401
from block import selective, tensors
from lab.accounting import flops, memory_bytes
from lab.base_model import BASE

B, T = 32, 128
need = memory_bytes(BASE, B, T)
budget = 0.85 * need["total"]
over = need["total"] - budget
table = tensors(BASE, B, T)
block_bytes = sum(b for b, _ in table.values())
block_flops = sum(f for _, f in table.values())
step_flops = 3 * flops(BASE, T, B)["total"]
inp = B * T * BASE.d * 4                         # a checkpointed block keeps its input
print(f"step needs {need['total'] / 2**20:.2f} MiB: parameters {need['parameters'] / 2**20:.2f}, "
      f"gradients {need['gradients'] / 2**20:.2f},")
print(f"  AdamW {need['optimiser'] / 2**20:.2f}, activations {need['activations'] / 2**20:.2f} "
      f"(a block {block_bytes / 2**20:.2f}); budget {budget / 2**20:.2f}, {over / 2**20:.2f} over")
saved_per_block = block_bytes - inp
plans = {"every block": (BASE.layers * saved_per_block - block_bytes, BASE.layers * block_flops)}
k = next(k for k in range(1, BASE.layers + 1) if k * saved_per_block - block_bytes >= over)
plans[f"{k} whole blocks"] = (k * saved_per_block - block_bytes, k * block_flops)
every_tensor = {f"{name} {i}": v for i in range(BASE.layers) for name, v in table.items()}
total = sum(b for b, _ in every_tensor.values())
dropped, kept, extra = selective(every_tensor, total - over)
plans[f"{len(dropped)} tensors"] = (total - kept, extra)
for label, (saved, extra) in plans.items():
    print(f"{label:15s}: saves {saved / 2**20:5.2f} MiB, fits {saved >= over}, recomputes "
          f"{extra / 1e6:6.1f} MFLOP, {100 * extra / step_flops:5.2f} % of the step")
print("recomputed tensors: " + ", ".join(sorted({n.rsplit(' ', 1)[0] for n in dropped})))
