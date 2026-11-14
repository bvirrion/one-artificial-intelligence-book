import torch
from copier import attention_only
from lab.base_model import base_model
from lab.interp import run_with_cache

model = attention_only(layers=2)
base, _ = base_model("base")
for name, m in (("attention-only", model), ("BASE", base)):
    count = sum(p.numel() for p in m.parameters())
    cfg = m.cfg
    print(f"{name:<15} {count:>9,} parameters: {cfg.layers} blocks, {cfg.heads} heads, "
          f"d = {cfg.d}, {cfg.block_size} positions")
ids = torch.randint(0, 512, (2, 64), generator=torch.Generator().manual_seed(0))
_, cache = run_with_cache(model, ids, ["attn.0", "mlp.0", "resid.0", "embed"])
added = cache["resid.0"] - cache["embed"]
print("block 0's feed-forward output, largest entry:", cache["mlp.0"].abs().max().item())
same = torch.allclose(added, cache["attn.0"], atol=1e-6)
print("block 0 adds only its attention output:", same)
