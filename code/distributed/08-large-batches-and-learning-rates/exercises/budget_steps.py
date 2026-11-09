"""Exercise 6: the mutant budget, counted in steps: every batch trains 100 steps at its square-root rate."""
import ast
from pathlib import Path

step = Path(__file__).resolve().parents[1] / "steps" / "s04_linear.py"
tree = ast.parse(step.read_text(encoding="utf8"))
tree.body = tree.body[: max(i for i, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef)) + 1]
space = {"__name__": "s04"}
exec(compile(tree, str(step), "exec"), space)
rate = space["RULES"]["square root"]
print("batch  examples  validation after 100 steps   validation after 12,800 examples")
for batch in (32, 128, 512, 2048):
    per_step, per_example = space["train"](batch, rate(batch), examples=100 * batch), space["train"](batch, rate(batch))
    print(f"{batch:5d}  {100 * batch:8,d}  {per_step:26.3f}   {per_example:32.3f}")
