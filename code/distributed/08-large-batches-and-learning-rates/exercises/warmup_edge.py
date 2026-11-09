"""Exercise 6: batch 512 at rate 4.0, past the edge, with longer and longer warmups."""
import ast
from pathlib import Path

step = Path(__file__).resolve().parents[1] / "steps" / "s08_warmup.py"
tree = ast.parse(step.read_text(encoding="utf8"))
tree.body = tree.body[: max(i for i, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef)) + 1]
space = {"__name__": "s08"}
exec(compile(tree, str(step), "exec"), space)
for warmup in (0.0, 0.25, 0.5, 1.0):
    for rate in (2.0, 4.0):
        val = space["train"](512, rate, warmup=warmup)
        print(f"batch 512, rate {rate}, warmup over {warmup:4.0%} of the 25 steps: validation {val:.3f}")
