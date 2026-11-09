"""Exercise 3: after fine-tuning without the mask, where the weights that are still exactly 0 are."""
from pathlib import Path

source = (Path(__file__).resolve().parents[1] / "steps" / "s05_mask_lost.py").read_text(encoding="utf8")
exec(source[: source.index('\nprint(f"after 300 steps')])  # pruned after finetune, matrices, corpus
import torch  # noqa: E402

still = {name: int((p == 0).sum()) for name, p in matrices(pruned)}  # noqa: F821
total = sum(still.values())
print(f"weights still 0: {total:,}")
for name, count in still.items():
    if count:
        print(f"  {name:28s} {count:7,}  ({count / total:.1%} of them)")
table = pruned.token.weight  # noqa: F821
rows = (table == 0).any(dim=1).nonzero().flatten()
seen = torch.bincount(corpus.train, minlength=table.shape[0]) > 0  # noqa: F821
print(f"token rows with a zero: {len(rows)}; of those, ids that never occur in the training text: "
      f"{int((~seen[rows]).sum())}, of which reserved ids 512-527: {int((rows >= 512).sum())}")
