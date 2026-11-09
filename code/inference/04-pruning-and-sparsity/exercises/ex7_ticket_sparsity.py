"""Exercise 7: the ticket experiment of s13 at 50% and at 95% pruning."""
from pathlib import Path

source = (Path(__file__).resolve().parents[1] / "steps" / "s13_ticket.py").read_text(encoding="utf8")
head, loop = source.split("\n\ntorch.set_num_threads(1)\n")
exec(head)
for sparsity in (0.5, 0.95):
    run = loop.replace("int(0.8 * len(weights))", f"int({sparsity} * len(weights))")
    exec("torch.set_num_threads(1)\n" + run.replace("(80% of", f"({sparsity:.0%} of"))
