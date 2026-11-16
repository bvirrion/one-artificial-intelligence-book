"""Exercise 6: parameters and operations per step of the DiT at three patch sizes."""
import _path  # noqa: F401
from lab.denoisers import DiT
from s02_down_up import CH18  # noqa: F401  (puts chapters 18 and 19 on the path)
from s06_cost import step_cost  # chapter 19

for p in (2, 4, 7):
    model = DiT(1, 28, patch=p, d=64, layers=4)
    flops = step_cost(model, (1, 28, 28), repeats=1)[0]
    io = sum(q.numel() for m in (model.patch_in, model.patch_out) for q in m.parameters())
    total = sum(q.numel() for q in model.parameters())
    print(f"patch {p}: {model.tokens:3} tokens, {total:,} parameters ({io:,} in and out,"
          f" {model.pos.numel():,} position), {flops / 1e9:.2f} GFLOP per step")
