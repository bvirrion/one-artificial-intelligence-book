"""Exercise 6: where block 0's heads look, by offset, on held-out text and on random tokens."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
from copier import copier, repeats  # noqa: E402
from lab.corpus import load_corpus  # noqa: E402
from lab.interp import run_with_cache  # noqa: E402

model, _ = copier()
text = repeats(load_corpus("base").val, 256, torch.Generator().manual_seed(6), share=0.0)[0]
r = torch.randint(0, 512, (64, 32), generator=torch.Generator().manual_seed(7))
t = torch.arange(8, 64)
print("data          head      offset 0   offset 1   offset 2   offset 3   farther")
for name, ids in (("text", text), ("random", torch.cat([r, r], 1))):
    _, cache = run_with_cache(model, ids, ["pattern.0"])
    for j in range(2):
        p = cache["pattern.0"][:, j]
        near = [p[:, t, t - k].mean().item() for k in range(4)]
        print(f"{name:<12}  head.0.{j}  " + "   ".join(f"{v:8.2f}" for v in near)
              + f"   {1 - sum(near):7.2f}")
