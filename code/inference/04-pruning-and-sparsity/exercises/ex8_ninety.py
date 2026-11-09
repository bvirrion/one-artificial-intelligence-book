"""Exercise 8: 90% global magnitude pruning, fine-tuned with the mask for 300 and then 1,200 steps in all."""
from pathlib import Path

source = (Path(__file__).resolve().parents[1] / "steps" / "s04_finetune.py").read_text(encoding="utf8")
exec(source[: source.index("\n\ntorch.set_num_threads")])  # model, val, prune, zeros, finetune, full_loss
import torch  # noqa: E402

torch.set_num_threads(1)
pruned, masks = prune(model, 0.9)  # noqa: F821
print(f"pruned 90%: loss {full_loss(pruned, val):.4f}")  # noqa: F821
finetune(pruned, masks, steps=300)  # noqa: F821
print(f"after 300 steps: zeros {zeros(pruned):.1%}, loss {full_loss(pruned, val):.4f}")  # noqa: F821
finetune(pruned, masks, steps=900, seed=7)  # noqa: F821
print(f"after 1,200 steps: zeros {zeros(pruned):.1%}, loss {full_loss(pruned, val):.4f}")  # noqa: F821
