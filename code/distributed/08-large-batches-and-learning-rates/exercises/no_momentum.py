"""Exercise 5: the grid of rates of s06 with plain SGD, no momentum."""
import ast
from pathlib import Path

step = Path(__file__).resolve().parents[1] / "steps" / "s06_best_lr.py"
tree = ast.parse(step.read_text(encoding="utf8"))
tree.body = tree.body[: max(i for i, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef)) + 1]
space = {"__name__": "s06"}
exec(compile(tree, str(step), "exec"), space)
space["MOMENTUM"] = 0.0  # plain SGD
RATES = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
print("plain SGD; batch  " + "  ".join(f"{rate:6.1f}" for rate in RATES) + "   best")
for batch in (32, 128, 512):
    losses = [space["train"](batch, rate) for rate in RATES]
    best = min(range(len(RATES)), key=lambda i: losses[i] if losses[i] == losses[i] else float("inf"))
    print(f"           {batch:5d}  " + "  ".join(f"{loss:6.3f}" for loss in losses) + f"   {RATES[best]:.1f}")
