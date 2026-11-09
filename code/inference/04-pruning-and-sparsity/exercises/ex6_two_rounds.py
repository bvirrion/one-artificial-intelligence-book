"""Exercise 6: 50% in two rounds (30% and 150 steps, then 50% and 150 steps) against one round of 300 steps."""
from pathlib import Path

source = (Path(__file__).resolve().parents[1] / "steps" / "s04_finetune.py").read_text(encoding="utf8")
exec(source[: source.index("\n\ntorch.set_num_threads")])  # model, val, prune, zeros, finetune, full_loss
import torch  # noqa: E402

torch.set_num_threads(1)
first, masks = prune(model, 0.3)  # noqa: F821
finetune(first, masks, steps=150)  # noqa: F821
second, masks = prune(first, 0.5)  # noqa: F821  (global again, over the fine-tuned weights; the 30% are still 0)
finetune(second, masks, steps=150, seed=7)  # noqa: F821  (new batches, not the first round's again)
print(f"two rounds: zeros {zeros(second):.1%}, loss {full_loss(second, val):.4f}")  # noqa: F821
